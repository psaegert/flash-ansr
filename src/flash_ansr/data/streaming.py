"""Shared-memory streaming of procedurally generated training samples."""

import math
import multiprocessing as mp
import signal
import warnings
from dataclasses import dataclass, replace
from multiprocessing import shared_memory
from multiprocessing.process import BaseProcess
from typing import Any, Callable, Literal

import numpy as np

from symbolic_data import ProblemSource

from simplipy.utils import substitute_constants
from symbolic_data.token_ops import tagged_canonical

from flash_ansr.data.holdout_family import holdout_family_error
from flash_ansr.data.serialization import (
    COMPACT_CONSTANT_TOKEN,
    HYPOTHESIS_TOKEN,
    MASK_MODE_TOKENS,
    MASKED_CONSTANT_TOKEN,
    PREDICT_CONSTANTS_END_TOKEN,
    PREDICT_CONSTANTS_START_TOKEN,
    PREDICT_RESIDUAL_END_TOKEN,
    PREDICT_RESIDUAL_START_TOKEN,
    COMPLEXITY_END_TOKEN,
    COMPLEXITY_RANGE_TOKEN,
    COMPLEXITY_START_TOKEN,
    POINT_END_TOKEN,
    POINT_START_TOKEN,
    PREDICT_Y_END_TOKEN,
    PREDICT_Y_START_TOKEN,
    TARGET_DIALECT_EXPLICIT,
    TARGET_DIALECT_TAGGED,
    serialize_constant_tokens,
    serialize_numeral_tokens,
    truncation_cuts_ieee754_span,
)
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils.cpus import available_cores
from flash_ansr.utils.numeric import NUMERIC_DTYPE_NP
from flash_ansr.preprocessing import FlashANSRPreprocessor
from flash_ansr.utils.ieee754 import (
    IEEE754_END_TOKEN,
    IEEE754_N_BYTES,
    IEEE754_SPAN_LENGTH,
    IEEE754_START_TOKEN,
    float64_to_byte_tokens,
)
from flash_ansr.utils.numerals import CONSTANTS_FORMAT as NUMERALS_FORMAT
from flash_ansr.utils.skeleton import (
    NonFiniteExpressionError, fittable_slots, literal_numerals, mask_literals_positional, numeral_value)
from flash_ansr.utils.tensor_ops import mask_unused_variable_columns
from flash_ansr.data.error_bars import problem_bars, rescale_bars
from flash_ansr.data.missing_values import draw_missing, encoder_view
from flash_ansr.data.noise_block import NOISE_END_TOKEN, NOISE_START_TOKEN, noise_items
from flash_ansr.data.distractors import ObservedColumns, draw_distractors, scale_distractors
from flash_ansr.data.units import UNITS_STATUSES, apply_units


def _tagged_canonical_mode(catalog: object) -> str | None:
    """The catalog's configured target canon (``simplify_mode``), or None for catalogs
    without the knob -- None keeps the engine-default tagged canonicalization."""
    mode = getattr(catalog, "simplify_mode", None)
    return str(mode) if mode is not None else None


# Per-position task-segment ids (metadata "task_segments"): the trainer splits the CE
# by these so each task's learning curve is visible on wandb.
TASK_SEGMENT_EXPRESSION = 0
TASK_SEGMENT_COMPLEXITY = 1
TASK_SEGMENT_PREDICT_Y = 2
TASK_SEGMENT_PREDICT_CONSTANTS = 3
TASK_SEGMENT_PREDICT_RESIDUAL = 4
TASK_SEGMENT_NOISE = 5


def draw_condition_mask(rng: np.random.Generator, condition_dropout: float) -> bool:
    """One per-instance condition-dropout draw (owner ruling: 10% condition dropout).

    Returns ``True`` (conditioned: keep the (X, y) data) with probability
    ``1 - condition_dropout`` and ``False`` (dropped: the model must predict
    unconditionally) with probability ``condition_dropout``. In the current
    cross-attention architecture a ``False`` routes the example to the learned
    ``null_memory`` (see FlashANSRModel.forward's condition_mask); under the planned
    v24 self-attn-only decoder this becomes SPAN OMISSION -- the data tokens are
    literally omitted from the sequence -- the cleaner formulation of the same ruling.

    Extracted as a seam so the draw is unit-testable with a seeded ``rng`` (rate and
    determinism); the streaming worker drives it with its own per-worker rng.
    """
    return bool(rng.random() >= condition_dropout)


@dataclass
class WorkerConfig:
    """Configuration passed to worker processes generating samples."""
    source_config: dict[str, Any]
    tokenizer: Tokenizer
    padding: Literal["random", "zero"]
    n_per_equation: int
    batch_size: int
    tokenizer_oov: Literal["unk", "raise"]
    worker_preprocess: bool
    max_seq_len: int
    preprocessor_prompt_config: dict[str, Any] | None
    unconditional_prob: float = 0.0
    target_dialect: str = TARGET_DIALECT_EXPLICIT
    complexity_block: dict[str, Any] | None = None
    predict_y_block: dict[str, Any] | None = None
    residual_block: dict[str, Any] | None = None
    mask_block: dict[str, Any] | None = None
    units_block: dict[str, Any] | None = None
    distractor_block: dict[str, Any] | None = None
    error_bars: bool = False
    noise_block: dict[str, Any] | None = None
    absent_inputs: str = "nan_bits"
    missing_values: dict[str, float] | None = None
    #: ``(seed, worker index)`` for a reproducible stream; ``None`` draws fresh entropy.
    seed: tuple[int, int] | None = None


#: Workers are SPAWNed, not forked. A trainer has CUDA initialised in the parent by the
#: time it opens a stream, and forking a CUDA process is undefined -- the child inherits
#: driver state it never initialised. Spawn costs a fresh interpreter per worker, paid
#: once per pool; `iterate(keep_alive=True)` is what keeps that off the validation path.
#: Everything the worker needs is picklable and passed explicitly: shared memory is
#: attached by NAME, and the source config is rebuilt into its own ProblemSource.
_MP = mp.get_context("spawn")


class SharedMemoryWorkerPool:
    """Manage worker processes that stream samples into shared memory."""

    def __init__(
        self,
        *,
        source: ProblemSource,
        tokenizer: Tokenizer,
        padding: Literal["random", "zero"],
        target_dialect: str = TARGET_DIALECT_EXPLICIT,
        complexity_block: dict[str, Any] | None = None,
        predict_y_block: dict[str, Any] | None = None,
        residual_block: dict[str, Any] | None = None,
        mask_block: dict[str, Any] | None = None,
        units_block: dict[str, Any] | None = None,
        distractor_block: dict[str, Any] | None = None,
        error_bars: bool = False,
        noise_block: dict[str, Any] | None = None,
        absent_inputs: str = "nan_bits",
        missing_values: dict[str, float] | None = None,
    ) -> None:
        self.source = source
        self.tokenizer = tokenizer
        self.padding = padding
        self.target_dialect = target_dialect
        self.complexity_block = complexity_block
        self.predict_y_block = predict_y_block
        self.residual_block = residual_block
        self.mask_block = mask_block
        self.units_block = units_block
        self.distractor_block = distractor_block
        # Error bars (owner 2026-12-05): per point, the lower and upper bar of every input column and of y, NaN where a
        # coordinate carries none (flash_ansr.data.error_bars). Emitted only when on: the buffer doubles the data's.
        self.error_bars = bool(error_bars)
        # Absent inputs and the missing-value prior (flash_ansr.data.missing_values): applied to the encoder's copy
        # of the inputs only, when the buffer is written; every target is computed from the complete data.
        self.absent_inputs = absent_inputs
        self.missing_values = missing_values
        # The noise block (owner 2026-12-05; flash_ansr.data.noise_block): prompted or hypothesized like complexity.
        self.noise_block = noise_block

        self._shms: dict[str, shared_memory.SharedMemory] = {}
        self.buffers: dict[str, np.ndarray] = {}
        self._work_queue: mp.Queue | None = None
        self._result_queue: mp.Queue | None = None
        self._available_slots_queue: mp.Queue | None = None
        self._workers: list[BaseProcess] = []
        self._num_workers = 0
        self.pool_size = 0
        self.worker_preprocess_enabled = False
        self._is_initialized = False
        self._init_signature: dict[str, Any] | None = None

    @property
    def is_initialized(self) -> bool:
        return self._is_initialized

    def initialize(
        self,
        *,
        prefetch_factor: int,
        batch_size: int,
        n_per_equation: int,
        max_seq_len: int,
        max_n_support: int | None = None,
        num_workers: int | None = None,
        tokenizer_oov: Literal["unk", "raise"] = "raise",
        worker_preprocess: bool = False,
        preprocessor_prompt_config: dict[str, Any] | None = None,
        unconditional_prob: float = 0.0,
        seed: int | None = None,
    ) -> None:
        """Allocate shared buffers and spin up producer workers (worker ``i`` seeded ``(seed, i)`` when given)."""
        # The shared buffers are sized from these; a live pool cannot serve a different
        # shape. Reuse is only valid for an identical request.
        signature = {
            "prefetch_factor": prefetch_factor,
            "batch_size": batch_size,
            "n_per_equation": n_per_equation,
            "max_seq_len": max_seq_len,
            "max_n_support": max_n_support,
            "num_workers": num_workers,
            "tokenizer_oov": tokenizer_oov,
            "worker_preprocess": worker_preprocess,
            "unconditional_prob": unconditional_prob,
            "seed": seed,
        }
        if self._is_initialized:
            if self._init_signature != signature:
                differing = sorted(k for k, v in signature.items()
                                   if (self._init_signature or {}).get(k) != v)
                raise RuntimeError(
                    f"a live worker pool was built for different settings ({', '.join(differing)}); "
                    "call `dataset.shutdown()` before iterating with new ones")
            return
        self._init_signature = signature

        self.worker_preprocess_enabled = worker_preprocess
        self._num_workers = available_cores() if num_workers is None else num_workers
        self.pool_size = self._num_workers * prefetch_factor

        if max_n_support is None:
            max_n_support = self.source.max_n_support
            if max_n_support is None:
                raise ValueError(
                    "Support sampler configuration must define a maximum support size via "
                    "'n_support_prior.kwargs.max_value' or an equivalent field."
                )

        shm_configs: dict[str, dict[str, Any]] = {
            "x_tensors": {
                "shape": (self.pool_size, batch_size, max_n_support, len(self.source.catalog.variables)),
                "dtype": NUMERIC_DTYPE_NP,
            },
            "y_tensors": {
                "shape": (self.pool_size, batch_size, max_n_support, 1),
                "dtype": NUMERIC_DTYPE_NP,
            },
            **({"err_tensors": {
                "shape": (self.pool_size, batch_size, max_n_support, len(self.source.catalog.variables) + 1, 2),
                "dtype": NUMERIC_DTYPE_NP,
            }} if self.error_bars else {}),
            "outlier_mask": {
                # per-point contamination labels from the source's noise mixture (all-zero
                # without one); float32 like data_attn_mask, bool-cast downstream
                "shape": (self.pool_size, batch_size, max_n_support),
                "dtype": np.float32,
            },
            "residual": {
                # per-point y_observed - f(x): what the residual head predicts. Exactly zero
                # everywhere when the source runs without a noise spec (y_noisy IS y_clean),
                # which is the correct target, not a missing one. Stored RAW and unscaled --
                # any ruler is a train-side choice (see Trainer.residual_scale), so the buffer
                # never bakes one in.
                "shape": (self.pool_size, batch_size, max_n_support),
                "dtype": NUMERIC_DTYPE_NP,
            },
            "data_attn_mask": {
                "shape": (self.pool_size, batch_size, max_n_support),
                "dtype": np.float32,
            },
            "input_ids": {
                "shape": (self.pool_size, batch_size, max_seq_len),
                "dtype": np.int64,
            },
        }

        self._shms = {
            name: shared_memory.SharedMemory(
                create=True,
                size=int(np.prod(cfg["shape"]) * np.dtype(cfg["dtype"]).itemsize),
            )
            for name, cfg in shm_configs.items()
        }
        for name, shm in self._shms.items():
            shm_configs[name]["name"] = shm.name

        self.buffers = {
            name: np.ndarray(cfg["shape"], dtype=cfg["dtype"], buffer=self._shms[name].buf)
            for name, cfg in shm_configs.items()
        }

        self._work_queue = _MP.Queue()
        self._result_queue = _MP.Queue()
        self._available_slots_queue = _MP.Queue()
        for idx in range(self.pool_size):
            self._available_slots_queue.put(idx)

        # Each worker rebuilds its OWN ProblemSource from this config (with its own post-fork rng)
        # for decorrelation; never pickle a live source. `problems_per_expression` carries the old
        # `n_per_equation` grouping so consecutive problems share a skeleton when n_per_equation > 1.
        # Shallow-copy the config + a fresh sampling sub-dict (do NOT deep-copy: a loaded validation
        # catalog instance can live under "catalog" and is shared/pickled to workers, not copied here).
        source_config = dict(self.source.config)
        source_config["sampling"] = {**self.source.config.get("sampling", {}), "problems_per_expression": n_per_equation}

        worker_config = WorkerConfig(
            source_config=source_config,
            tokenizer=self.tokenizer,
            padding=self.padding,
            n_per_equation=n_per_equation,
            batch_size=batch_size,
            tokenizer_oov=tokenizer_oov,
            worker_preprocess=worker_preprocess,
            max_seq_len=max_seq_len,
            preprocessor_prompt_config=preprocessor_prompt_config,
            unconditional_prob=unconditional_prob,
            target_dialect=self.target_dialect,
            complexity_block=self.complexity_block,
            predict_y_block=self.predict_y_block,
            residual_block=self.residual_block,
            mask_block=self.mask_block,
            units_block=self.units_block,
            distractor_block=self.distractor_block,
            error_bars=self.error_bars,
            noise_block=self.noise_block,
            absent_inputs=self.absent_inputs,
            missing_values=self.missing_values,
        )

        self._workers = []
        for index in range(self._num_workers):
            process = _MP.Process(
                target=_producer_worker,
                args=(self._work_queue, self._result_queue, shm_configs,
                      worker_config if seed is None else replace(worker_config, seed=(seed, index))),
                daemon=True,
            )
            process.start()
            self._workers.append(process)

        self._is_initialized = True

    def shutdown(self) -> None:
        """Tear down workers and release shared resources."""
        if not self._is_initialized:
            return

        if self._work_queue is None or self._result_queue is None or self._available_slots_queue is None:
            raise RuntimeError("Multiprocessing resources are not properly initialized.")

        try:
            for _ in range(self._num_workers):
                self._work_queue.put(None)

            for process in self._workers:
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()

            for shm in self._shms.values():
                shm.close()
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        finally:
            self._is_initialized = False
            self._init_signature = None
            self._shms.clear()
            self.buffers = {}
            self._work_queue = None
            self._result_queue = None
            self._available_slots_queue = None
            self._workers.clear()
            self._num_workers = 0
            self.pool_size = 0
            self.worker_preprocess_enabled = False

    def acquire_slot(self) -> int:
        """Reserve a buffer slot for a forthcoming job."""
        if self._available_slots_queue is None:
            raise RuntimeError("Multiprocessing resources are not properly initialized.")
        return self._available_slots_queue.get()

    def submit_job(self, slot_idx: int, n_support: int | None) -> None:
        """Queue a work item for a specific slot."""
        if self._work_queue is None:
            raise RuntimeError("Multiprocessing resources are not properly initialized.")
        self._work_queue.put((slot_idx, n_support))

    def get_completed_slot(self) -> "tuple[int, dict[str, Any] | None]":
        """Block until a filled slot is available; returns (slot_idx, metadata payload).

        The payload rides the result queue itself (a direct pipe with a per-process
        feeder thread) instead of a SyncManager list proxy: every proxy access was a
        synchronous round-trip through the single-threaded manager process, pickling
        the full 128-instance payload -- one global serialization point shared by all
        workers AND the consumer, measured to cap the whole pool at ~2.4 batches/s
        regardless of worker count (2026-08-31).
        """
        if self._result_queue is None:
            raise RuntimeError("Multiprocessing resources are not properly initialized.")
        return self._result_queue.get()

    def release_slot(self, slot_idx: int) -> None:
        """Return a slot to the available pool after consumption."""
        if self._available_slots_queue is None:
            raise RuntimeError("Multiprocessing resources are not properly initialized.")
        self._available_slots_queue.put(slot_idx)


def _producer_worker(
    work_queue: mp.Queue,
    result_queue: mp.Queue,
    shm_configs: dict[str, dict[str, Any]],
    worker_config: WorkerConfig,
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # One torch thread per worker (the policy torch's own DataLoader workers use).
    # The default gives EVERY worker an intra-op pool sized to all cores: measured 66
    # threads per worker, ~2,100 threads across 32 workers, spin-waiting the machine
    # away between the workers' tiny elementwise slot writes -- the pool's throughput
    # was a workers-count-independent ~330 inst/s pie while 32 bare generation
    # processes did 957 inst/s on the same box (2026-08-31). The ops here are
    # elementwise (mask/pad/copy), so the thread count cannot change any value.
    # (torch is already loaded in this process via flash_ansr's import chain; it is
    # just not bound in this module's namespace.)
    import torch

    torch.set_num_threads(1)
    # One per-worker Generator created in the CHILD: distinct streams per worker for
    # decorrelation (replaces the old getpid()-based global np.random/random seeding).
    # A seeded pool gives worker i the seed (seed, i).
    worker_rng = np.random.default_rng(None if worker_config.seed is None else list(worker_config.seed))

    tokenizer = worker_config.tokenizer
    padding = worker_config.padding
    batch_size = worker_config.batch_size
    tokenizer_oov = worker_config.tokenizer_oov
    worker_preprocess = worker_config.worker_preprocess
    max_seq_len = worker_config.max_seq_len
    prompt_config = worker_config.preprocessor_prompt_config
    unconditional_prob = worker_config.unconditional_prob

    # Each worker builds its own ProblemSource (and thus its own catalog/engine) from the picklable
    # config, driven by this worker's rng. `catalog` is reused for the preprocessor + variables.
    source = ProblemSource(worker_config.source_config, rng=worker_rng)
    catalog = source.catalog
    # The worker's own catalog gets the same holdout-family check as the parent's (FlashANSRDataset.from_config).
    # A mismatch is raised inside the job loop, once a slot is held, so it reaches the consumer as a worker_error
    # instead of a producer that dies before its first slot.
    holdout_family_mismatch = holdout_family_error(worker_config.source_config.get("catalog"), catalog,
                                                   where="streaming worker")
    simplipy_engine = catalog.simplipy_engine
    variables = catalog.variables

    masked_constant_id = (int(tokenizer[MASKED_CONSTANT_TOKEN])

                          if MASKED_CONSTANT_TOKEN in tokenizer else -1)

    bos_token_id = tokenizer["<bos>"]
    eos_token_id = tokenizer["<eos>"]
    has_expression_wrappers = "<expression>" in tokenizer and "</expression>" in tokenizer

    # ieee754_mixed constants representation: serialize each <constant> occurrence per-constant
    # as an <ieee754> byte span, or -- for a CALLER-supplied number -- a compact <float> (value on the
    # numeric channel), driven by this worker's rng.
    # The integer-fraction format (flash_ansr.utils.numerals) has no spans: every target is the masked form,
    # fittable literals as <constant> and structural numbers as integer tokens, and a sequence must fit
    # max_seq_len whole (no truncation of any kind; an overlong one is an error, not a filter).
    numeral_format = tokenizer.constants_format == NUMERALS_FORMAT
    ieee754_start_id = -1 if numeral_format else int(tokenizer[IEEE754_START_TOKEN])
    ieee754_end_id = -1 if numeral_format else int(tokenizer[IEEE754_END_TOKEN])
    # Target dialect (contract A3): targets are the engine's TAGGED CANONICAL output,
    # produced by simplify IN the tagged dialect per problem (literals fold canonically, so
    # it cannot be cached per skeleton). 'explicit' (default) keeps today's prefix targets.
    tagged_targets = worker_config.target_dialect == TARGET_DIALECT_TAGGED
    # The tagged canonicalization runs in the catalog's CONFIGURED target canon
    # (owner ruling 2026-08-31): a corpus whose prefix targets are permissive-canonical
    # is permissive-canonical in the tagged dialect too. Catalogs without the knob
    # (curated pools) resolve to None = the engine's default mode, the historical call.
    tagged_canon_mode = _tagged_canonical_mode(catalog)
    # Task blocks: <complexity> conditioning/prediction and <predict_y> auxiliary
    # blocks (validated at dataset init: mixed constants + wrapper/block tokens present).
    # The harness owns the grammar; the model owns the content: every opener / format
    # selector / <float> value position is loss-masked (task_mask True), supervision
    # lands on content bytes and closing tags only.
    complexity_cfg = worker_config.complexity_block
    mask_cfg = worker_config.mask_block
    predict_y_cfg = worker_config.predict_y_block
    residual_cfg = worker_config.residual_block
    # Units augmentation (owner rulings 2026-10-08/09): a change of units along the law's own dimensional
    # symmetry, applied to the data and the target's literal VALUES after the u-space draw (noise and
    # outliers included) and before unused columns are zeroed; the target's tokens never change. A re-valued
    # target is re-checked against the catalog's holdout pools (see flash_ansr.data.units).
    units_cfg = worker_config.units_block
    # Distractors (owner rulings 2026-11-13; flash_ansr.data.distractors): some unused columns keep their drawn
    # values instead of being zeroed; on a unit-changed instance each borrows a used variable's power of two.
    distractor_cfg = worker_config.distractor_block if worker_config.padding == "zero" else None
    # Absent inputs and missing values (flash_ansr.data.missing_values): only the encoder's copy changes.
    absent_as_nan = worker_config.absent_inputs == "zero"
    missing_cfg = worker_config.missing_values if absent_as_nan else None
    variable_set = set(variables)
    held_out_fn: Callable[[list[str]], bool] | None = None
    if units_cfg is not None and hasattr(catalog, "is_held_out"):
        def _held_out(tokens: list[str]) -> bool:
            return bool(catalog.is_held_out(list(simplipy_engine.to_prefix(list(tokens))), [],
                                            assume_canonical=False))
        held_out_fn = _held_out
    # The residual block needs a noise mixture to have anything to predict: without one
    # y_encoder IS y_clean and every target is exactly 0.0.
    noise_spec = getattr(source, "noise_spec", None)
    noise_cfg = worker_config.noise_block
    task_blocks_on = (complexity_cfg is not None or predict_y_cfg is not None
                      or mask_cfg is not None or residual_cfg is not None or noise_cfg is not None)

    if "<expression>" in tokenizer and "</expression>" not in tokenizer:
        warnings.warn(
            "Tokenizer defines '<expression>' but misses '</expression>'; training batches will omit expression terminators.",
            RuntimeWarning,
            stacklevel=2,
        )
    if "</expression>" in tokenizer and "<expression>" not in tokenizer:
        warnings.warn(
            "Tokenizer defines '</expression>' but misses '<expression>'; training batches will omit expression prefixes.",
            RuntimeWarning,
            stacklevel=2,
        )
    preprocessor: FlashANSRPreprocessor | None = None
    if worker_preprocess and prompt_config is not None:
        preprocessor = FlashANSRPreprocessor(
            simplipy_engine=simplipy_engine,
            tokenizer=tokenizer,
            catalog=catalog,
            prompt_config=prompt_config,
            rng=worker_rng,
        )

    shms = {name: shared_memory.SharedMemory(name=cfg["name"]) for name, cfg in shm_configs.items()}
    pools = {name: np.ndarray(cfg["shape"], dtype=cfg["dtype"], buffer=shms[name].buf) for name, cfg in shm_configs.items()}

    # One source iterator for the worker's lifetime: the source yields ready Problems (handling
    # skeleton sampling + support sampling internally, with the per-sample support size drawn from
    # the catalog's prior). Consecutive problems share a skeleton when problems_per_expression > 1.
    # The structure x shape noise model asks which columns an instance will show BEFORE it draws the noise, so that
    # errors in x and the y noise's `input` structure fall on visible columns only, used and distractor alike
    # (exchangeable: noise must not tell the two apart). The distractor choice is made there, once.
    if getattr(noise_spec, "structure", None) is not None and hasattr(source, "observed_columns"):
        source.observed_columns = ObservedColumns(distractor_cfg, padding)
    problem_iter = iter(source)

    try:
        while True:
            job = work_queue.get()
            if job is None:
                break

            # The per-job n_support is IGNORED: the source config (`n_support: prior`) governs the
            # per-sample support size. The slot index is the only field we consume here.
            slot_idx, _ = job
            if holdout_family_mismatch is not None:
                raise holdout_family_mismatch

            x_tensors_batch = pools["x_tensors"][slot_idx]
            y_tensors_batch = pools["y_tensors"][slot_idx]
            data_attn_mask_batch = pools["data_attn_mask"][slot_idx]
            outlier_mask_batch = pools["outlier_mask"][slot_idx]
            err_tensors_batch = pools["err_tensors"][slot_idx] if worker_config.error_bars else None
            residual_batch = pools["residual"][slot_idx]
            input_ids_batch = pools["input_ids"][slot_idx]

            constants_batch = []
            metadata_batch = []
            preprocessed_batch: list[dict[str, Any]] | None = [] if preprocessor is not None else None
            n_dropped_truncation = 0
            n_dropped_nonfinite = 0
            n_numerals_out_of_set = 0
            n_skipped_task_blocks = 0
            units_counts = {status: 0 for status in UNITS_STATUSES}
            units_redraws = 0
            distractor_counts = {"n_distractor_instances": 0, "n_distractor_columns": 0,
                                 "n_distractor_scale_fallbacks": 0}
            missing_counts = {"n_missing_instances": 0, "n_missing_values": 0}

            i = 0
            while i < batch_size:
                problem = next(problem_iter)
                if problem.is_placeholder:
                    continue

                x_support = problem.x_support
                y_support = problem.y_support
                # The encoder fits what a model would OBSERVE: the noisy targets (identical
                # to the clean ones whenever the source ran without a noise spec). The clean
                # y_support stays local for tasks that must not learn the noise.
                y_encoder = problem.y_support_noisy
                outlier_mask = problem.outlier_mask_support
                # Errors in x (structure x shape noise model): the encoder sees the OBSERVED inputs, while the clean
                # x_support stays the inputs the clean y belongs to (predict_y's query, the units check). None <=> x
                # was not noised. Bars: (n, d + 1, 2), NaN where a coordinate carries none.
                x_noisy = getattr(problem, "x_support_noisy", None)
                x_noisy = None if x_noisy is None else np.array(x_noisy, dtype=np.float64, copy=True)
                bars = problem_bars(problem, len(variables)) if err_tensors_batch is not None else None

                # symbolic-data >= 0.14: generative catalogs yield CONCRETE expressions
                # (literal values inside the tokens, ``problem.constants`` empty); masking
                # is downstream policy. Reconstruct the training contract here: the
                # concrete expression, and the positionally masked skeleton with the
                # extracted values aligned 1:1 to its '<constant>' placeholders (the
                # alignment the numeric head trains on). Placeholder-style problems
                # (curated pools) still substitute their carried constants first, so both
                # problem shapes take the same path.
                expression = substitute_constants(
                    list(problem.skeleton), values=list(problem.constants), inplace=False)
                site_numerals: list[str] | None = None
                if tagged_targets:
                    # The tagged canonical differs STRUCTURALLY from the prefix canonical
                    # (rational literal spellings, negative exponents absorbed into pow,
                    # negation distributed into <sub> sections) -- see
                    # symbolic_data.token_ops.tagged_canonical. np.pi/np.e stay symbolic
                    # tokens; every NUMERIC literal is extracted for ieee754 serialization.
                    try:
                        target_expression = tagged_canonical(
                            simplipy_engine, expression, mode=tagged_canon_mode)
                        skeleton, literal_values = mask_literals_positional(
                            simplipy_engine, target_expression, keep_specials=True)
                        site_numerals = (literal_numerals(simplipy_engine, target_expression, keep_specials=True)
                                         if numeral_format else None)
                    except NonFiniteExpressionError:
                        # Minted by OUR tagged simplify call (the producer validated the
                        # prefix form finite), so this is candidate-direction semantics:
                        # drop the instance and count it, like a span-cutting truncation.
                        n_dropped_nonfinite += 1
                        continue
                else:
                    skeleton, literal_values = mask_literals_positional(
                        simplipy_engine, expression)
                literals = np.asarray(literal_values, dtype=NUMERIC_DTYPE_NP)

                units_meta: dict[str, Any] | None = None
                if units_cfg is not None:
                    units_result = apply_units(
                        engine=simplipy_engine, target_tokens=target_expression, literals=literals,
                        x_support=x_support, y_support=y_support, y_encoder=y_encoder, variables=variables,
                        rng=worker_rng, cfg=units_cfg, is_held_out=held_out_fn)
                    units_counts[units_result.status] += 1
                    units_redraws += units_result.redraws
                    x_support, y_support, y_encoder = (
                        units_result.x_support, units_result.y_support, units_result.y_encoder)
                    literals = units_result.literals
                    if units_result.change is not None:
                        units_meta = {"z": dict(units_result.change.z), "zy": int(units_result.change.zy)}
                        column = {name: k for k, name in enumerate(variables)}
                        if x_noisy is not None:     # the same exact change of units on the observed inputs
                            for name, zv in units_meta["z"].items():
                                if name in column and zv:
                                    x_noisy[:, column[name]] = np.ldexp(x_noisy[:, column[name]], int(zv))
                        if bars is not None:
                            bars = rescale_bars(bars, variables, units_meta["z"], units_meta["zy"])
                        # The concrete expression must describe the data it is stored with.
                        expression = list(simplipy_engine.to_prefix(list(units_result.revalued_tokens or [])))

                distractor_meta: dict[str, Any] | None = None
                kept: list[str] = []
                if distractor_cfg is not None:
                    used_variables = {token for token in skeleton if token in variable_set}
                    observed = problem.noise.get("observed") if isinstance(problem.noise, dict) else None
                    if observed is not None:    # chosen by ObservedColumns before the noise was drawn
                        names = list(getattr(problem, "variables", None) or variables)
                        chosen = [names[int(k)] for k in observed
                                  if names[int(k)] in variable_set and names[int(k)] not in used_variables]
                        distractors = scale_distractors(
                            x_support=x_support, columns=chosen, variables=variables, used=used_variables,
                            rng=worker_rng, unit_z=None if units_meta is None else units_meta["z"])
                    else:
                        distractors = draw_distractors(
                            x_support=x_support, variables=variables, used=used_variables, rng=worker_rng,
                            cfg=distractor_cfg, unit_z=None if units_meta is None else units_meta["z"])
                    kept = distractors.columns
                    for name, zd in distractors.scales.items():   # the same exact rescale on the observed copy
                        k = variables.index(name)
                        if x_noisy is not None:
                            x_noisy[:, k] = np.ldexp(x_noisy[:, k], int(zd))
                        if bars is not None:
                            bars[:, k] = np.ldexp(bars[:, k], int(zd))
                    if kept:
                        distractor_counts["n_distractor_instances"] += 1
                        distractor_counts["n_distractor_columns"] += len(kept)
                        distractor_counts["n_distractor_scale_fallbacks"] += distractors.scale_fallbacks
                        distractor_meta = {"columns": list(kept), "scales": dict(distractors.scales)}

                mask_unused_variable_columns(
                    arrays=(x_support,) if x_noisy is None else (x_support, x_noisy),
                    variables=variables,
                    skeleton_tokens=skeleton,
                    padding=padding,
                    keep=kept,
                )
                if bars is not None and padding == "zero":
                    # a zeroed column carries no bar: the model must not see a bar on a column that is not there
                    visible = {token for token in skeleton if token in variable_set} | set(kept)
                    for k, name in enumerate(variables):
                        if name not in visible:
                            bars[:, k] = np.nan

                # The columns the encoder sees (the law's own and its distractors) and, with the missing-value
                # prior, which of their values it does not see. Drawn here, on the complete rows; rows the task
                # blocks remove below are removed from the mask too.
                visible_columns: list[int] = []
                missing: np.ndarray | None = None
                if absent_as_nan:
                    shown = {token for token in skeleton if token in variable_set} | set(kept)
                    visible_columns = [k for k, name in enumerate(variables[:x_support.shape[1]]) if name in shown]
                    if missing_cfg is not None:
                        missing = draw_missing(x_support.shape[0], x_support.shape[1], visible_columns, worker_rng,
                                               missing_cfg)

                # Drawn BEFORE the task blocks: an unconditioned (condition-dropout) instance
                # still gets a predict_y block, but pinned to the SUFFIX so the expression is in
                # scope -- see the placement comment below. The worker rng is entropy-seeded, so
                # moving this draw ahead of serialization changes no reproducibility contract.
                condition_mask_value: bool | None = None
                if unconditional_prob > 0.0:
                    condition_mask_value = draw_condition_mask(worker_rng, unconditional_prob)

                # Promptable-mask machinery. Every decision is PER SLOT over the tagged
                # canonical's literal sites -- exactly the slots the byte serialization
                # fills -- so the placeheld values stay recoverable for the
                # <predict_constants> block.
                #
                #   flag 'all'       -> every slot placeheld (deterministic).
                #   flag 'fittable'  -> simplipy's mask_fittable per slot (deterministic).
                #   unflagged partial-> per-slot three-way draw (random harness choice).
                #
                # The flag is an EMISSION-FORMAT directive: under a flag the placeholder
                # pattern is policy-determined and the placeholders are supervised; in a
                # partial instance the pattern is a random draw, so the placeholders are
                # context-only (loss-masked below). Either half without the other would
                # train noise or unlearn masked emission.
                mask_mode: str | None = None
                partial_instance = False
                n_slots = len(literals)
                placeheld: list[bool] = [False] * n_slots
                if mask_cfg is not None:
                    mask_draw = worker_rng.random()
                    if mask_draw < float(mask_cfg["p_mask_all"]):
                        mask_mode = "all"
                        placeheld = [True] * n_slots
                    elif mask_draw < float(mask_cfg["p_mask_all"]) + float(mask_cfg["p_mask_fittable"]):
                        mask_mode = "fittable"
                        placeheld = fittable_slots(
                            simplipy_engine,
                            target_expression if tagged_targets else expression)
                        assert len(placeheld) == n_slots, "slot alignment broke"
                    elif n_slots > 0 and worker_rng.random() < float(mask_cfg["p_partial"]):
                        partial_instance = True
                        placeheld = [bool(worker_rng.random() < float(mask_cfg["p_placeheld"]))
                                     for _ in range(n_slots)]
                # Placeholders are positional and naive: each placeheld literal site
                # becomes a <constant> for the model to predict, and that site's value is
                # the block's ground truth. A structurally spelled rational contributes one
                # slot per literal, so `3 / 2` masks to `<constant> / <constant>` and trains
                # as two predictions.
                placeheld_values = [float(v) for v, ph in zip(literals, placeheld) if ph]

                if numeral_format:
                    # The one target format: simplipy's mask_fittable per slot, structural numbers spelled from
                    # the numeral SimpliPy wrote (exact; a float would not tell 1/3 from 0.3333...).
                    assert site_numerals is not None   # the numeral format is tagged-only (FlashANSRDataset)
                    fittable = fittable_slots(simplipy_engine, target_expression)
                    if not len(fittable) == len(site_numerals) == n_slots:
                        raise ValueError(f"literal slots misaligned: {len(fittable)} fittable flags, "
                                         f"{len(site_numerals)} numerals, {n_slots} values in {target_expression!r}")
                    spelled_numerals: list[str | None] = []
                    for numeral, is_fittable, value in zip(site_numerals, fittable, literals):
                        if is_fittable:
                            spelled_numerals.append(None)
                            continue
                        # A structural literal is a pure number: the units change never re-values it. If it did,
                        # the spelled numeral would state a value the data does not follow.
                        stated = numeral_value(numeral)
                        if stated is None or stated != float(value):
                            raise ValueError(f"structural literal {numeral!r} now holds {float(value)!r}: a change "
                                             f"of units re-valued a pure number in {target_expression!r}")
                        spelled_numerals.append(numeral)
                    serialized_tokens, body_numeric, n_out_of_set = serialize_numeral_tokens(
                        skeleton, spelled_numerals)
                    n_numerals_out_of_set += n_out_of_set
                elif any(placeheld):
                    # Placeholders ARE simplipy's <constant>: the serializer's
                    # None entries keep them, value entries fill the kept slots.
                    constants_opt: list[float | None] = [
                        None if ph else float(v) for v, ph in zip(literals, placeheld)]
                    serialized_tokens, body_numeric = serialize_constant_tokens(
                        skeleton, constants_opt)
                else:
                    # Raises on non-finite constants: the generator must never emit them.
                    serialized_tokens, body_numeric = serialize_constant_tokens(
                        skeleton, literals)
                tokens_to_encode = serialized_tokens
                if has_expression_wrappers:
                    tokens_to_encode = ["<expression>", *tokens_to_encode, "</expression>"]
                    if body_numeric is not None:
                        body_numeric = [float("nan"), *body_numeric, float("nan")]

                # ---- v24 task blocks ------------------------------------------------------
                # Attached only within the sequence budget: an over-budget block is SKIPPED
                # (counted, never silent) rather than dropping the instance, so the blocks
                # add ZERO truncation pressure -- the expression prior's truncation shaping
                # stays exactly what it is without the features.
                complexity_draw: dict[str, Any] | None = None
                noise_block_variant: str | None = None
                noise_block_items: list | None = None
                predict_y_draw: dict[str, Any] | None = None
                residual_draw: dict[str, Any] | None = None
                task_mask: list[bool] | None = None
                task_segments: list[int] | None = None
                block_order: dict[str, list[str]] | None = None
                predict_constants_draw: dict[str, Any] | None = None
                if task_blocks_on:
                    budget = max_seq_len - (len(tokens_to_encode) + 2)  # <bos> ... <eos>
                    # Blocks are built as ELEMENTS and assembled at the end (owner
                    # ruling 2026-08-24): truly commutative prefix elements are PERMUTED
                    # per instance so none welds to a position; the hypothesis element is
                    # pinned LAST (from the flag on, the pen is the model's until
                    # <expression>); the two suffix blocks swap 50/50. The drawn order is
                    # recorded in metadata for later splits.
                    # element = (name, tokens, numeric, masked, segments)
                    prefix_elements: list[tuple] = []
                    # every hypothesized block, in their fixed order: the noise model, then complexity
                    hypothesis_elements: list[tuple] = []
                    suffix_elements: list[tuple] = []

                    if mask_mode is not None and budget < 1:
                        # No room for even the flag (audit 2026-08-24): emitting the
                        # masked body flag-less would violate flag <=> format, and
                        # letting truncation cut the wrapper emitted broken rows.
                        n_dropped_truncation += 1
                        continue
                    if mask_mode is not None:
                        # The emission-format directive: harness-owned, never supervised.
                        prefix_elements.append(("mask_flag", [MASK_MODE_TOKENS[mask_mode]],
                                                [float("nan")], [True],
                                                [TASK_SEGMENT_EXPRESSION]))
                        budget -= 1

                    complexity_mode = None
                    if complexity_cfg is not None:
                        # Three-way instance draw (priors pinned in the config): hypothesis
                        # mode / prompted block / absent.
                        mode_draw = worker_rng.random()
                        if mode_draw < float(complexity_cfg["p_hypothesize"]):
                            complexity_mode = "hypothesis"
                        elif mode_draw < float(complexity_cfg["p_hypothesize"]) + float(complexity_cfg["p_present"]):
                            complexity_mode = "prompted"
                    if complexity_mode is not None:
                        assert complexity_cfg is not None  # complexity_mode implies the config
                        # mu of the MASKED target (a <constant> prices one symbol unit): the
                        # only complexity a user can state at inference without knowing the
                        # constants. complexity() measures the canonical form, so the target
                        # dialect does not matter. Exact in float64 (mu < 2**53 with room to spare).
                        mu = int(simplipy_engine.complexity(list(skeleton)))
                        if complexity_mode == "hypothesis":
                            # The harness-inserted flag LICENSES self-initiated property
                            # blocks: the flag itself is never supervised (only the harness
                            # may utter it), but everything after it -- opener, format
                            # selector, bytes, closers -- is the model's own hypothesis
                            # and carries loss.
                            # The flag is NOT part of this block: it is the BOUNDARY, emitted
                            # once (below) after every given element. Everything from it to
                            # </expression> is the model's, so the opener carries loss too.
                            block_tokens = [COMPLEXITY_START_TOKEN, IEEE754_START_TOKEN,
                                            *float64_to_byte_tokens(float(mu)),
                                            IEEE754_END_TOKEN, COMPLEXITY_END_TOKEN]
                            block_numeric = [float("nan")] * len(block_tokens)
                            block_masked = [False] * len(block_tokens)
                            variant = "hypothesis"
                        else:
                            # PROMPTED: the caller states the complexity, so it is compact and
                            # entirely harness-owned. The bytes spelling belongs to the
                            # hypothesis circumstance alone (owner ruling 2026-08-27).
                            # The stated form (owner 2026-12-05): exact, (mean, spread) or a [lower, upper] range,
                            # mixed by complexity_block.forms (FlashANSRDataset fills it in for every config).
                            forms = complexity_cfg.get("forms") or (
                                {"spread": 1.0} if complexity_cfg.get("spread") is not None else {"exact": 1.0})
                            form_draw, form = float(worker_rng.random()), None
                            for form_name in ("exact", "spread", "bounds"):
                                if form_name in forms:
                                    form = form_name
                                    form_draw -= float(forms[form_name])
                                    if form_draw < 0.0:
                                        break
                            if form == "exact":
                                block_tokens = [COMPLEXITY_START_TOKEN, COMPACT_CONSTANT_TOKEN, COMPLEXITY_END_TOKEN]
                                block_numeric = [float("nan"), float(mu), float("nan")]
                                block_masked = [True, True, True]
                                variant = "float"
                            elif form == "spread":
                                # A mean and a spread (owner rulings 2026-11-13): the caller states roughly
                                # where the complexity lies, sigma log-normal in complexity units, the stated
                                # mean mu + sigma * eps. sigma -> 0 is the exact statement.
                                spread_cfg = complexity_cfg["spread"]
                                complexity_sigma = float(spread_cfg["median"]) * math.exp(
                                    float(spread_cfg["log_sd"]) * float(worker_rng.standard_normal()))
                                complexity_stated = float(mu) + complexity_sigma * float(worker_rng.standard_normal())
                                block_tokens = [COMPLEXITY_START_TOKEN, COMPACT_CONSTANT_TOKEN, COMPACT_CONSTANT_TOKEN,
                                                COMPLEXITY_END_TOKEN]
                                block_numeric = [float("nan"), complexity_stated, complexity_sigma, float("nan")]
                                block_masked = [True, True, True, True]
                                variant = "spread"
                            else:
                                # A range (owner 2026-12-05): the true complexity lies uniformly inside
                                # [lower, upper]; the half-width is log-normal like the spread. The lower bound is
                                # clipped at 0 (no complexity is negative), so "at most upper" is a range too.
                                bounds_cfg = complexity_cfg["bounds"]
                                half_width = float(bounds_cfg["median"]) * math.exp(
                                    float(bounds_cfg["log_sd"]) * float(worker_rng.standard_normal()))
                                complexity_low = float(mu) - 2.0 * half_width * float(worker_rng.random())
                                complexity_high = complexity_low + 2.0 * half_width
                                complexity_low = max(complexity_low, 0.0)
                                block_tokens = [COMPLEXITY_START_TOKEN, COMPLEXITY_RANGE_TOKEN, COMPACT_CONSTANT_TOKEN,
                                                COMPACT_CONSTANT_TOKEN, COMPLEXITY_END_TOKEN]
                                block_numeric = [float("nan"), float("nan"), complexity_low, complexity_high,
                                                 float("nan")]
                                block_masked = [True] * 5
                                variant = "bounds"
                        # +1 for the standalone <hypothesize> boundary this variant needs.
                        need = len(block_tokens) + (1 if variant == "hypothesis" else 0)
                        if need <= budget:
                            budget -= need
                            element = ("complexity", block_tokens, block_numeric, block_masked,
                                       [TASK_SEGMENT_COMPLEXITY] * len(block_tokens))
                            if variant == "hypothesis":
                                hypothesis_elements.append(element)
                            else:
                                prefix_elements.append(element)
                            complexity_draw = {"mu": mu, "variant": variant}
                            if variant == "spread":
                                complexity_draw.update(stated=complexity_stated, sigma=complexity_sigma)
                            elif variant == "bounds":
                                complexity_draw.update(low=complexity_low, high=complexity_high)
                        else:
                            n_skipped_task_blocks += 1

                    # The noise block (owner 2026-12-05): the noise model that generated the data, from the
                    # problem's realized draw. Three-way draw like complexity: hypothesized (after the licence,
                    # spelled in bytes, supervised), prompted (compact, harness-owned) or absent. Outliers are not
                    # in it: the outlier head's pre-pass is their hypothesis.
                    noise_mode = None
                    if noise_cfg is not None:
                        mode_draw = worker_rng.random()
                        if mode_draw < float(noise_cfg["p_hypothesize"]):
                            noise_mode = "hypothesis"
                        elif mode_draw < float(noise_cfg["p_hypothesize"]) + float(noise_cfg["p_present"]):
                            noise_mode = "prompted"
                    if noise_mode is not None:
                        items = noise_items(problem.noise, variables)
                        if items is None:
                            n_skipped_task_blocks += 1
                        else:
                            hypothesized = noise_mode == "hypothesis"
                            block_tokens, block_numeric = [NOISE_START_TOKEN], [float("nan")]
                            for token, value in items:
                                if token is not None:
                                    block_tokens.append(token)
                                    block_numeric.append(float("nan"))
                                elif hypothesized:
                                    span = [IEEE754_START_TOKEN, *float64_to_byte_tokens(float(value)),
                                            IEEE754_END_TOKEN]
                                    block_tokens += span
                                    block_numeric += [float("nan")] * len(span)
                                else:
                                    block_tokens.append(COMPACT_CONSTANT_TOKEN)
                                    block_numeric.append(float(value))
                            block_tokens.append(NOISE_END_TOKEN)
                            block_numeric.append(float("nan"))
                            # +1 for the <hypothesize> boundary unless a hypothesized complexity already paid for it
                            need = len(block_tokens) + (1 if hypothesized and not hypothesis_elements else 0)
                            if need <= budget:
                                budget -= need
                                element = ("noise", block_tokens, block_numeric,
                                           [not hypothesized] * len(block_tokens),
                                           [TASK_SEGMENT_NOISE] * len(block_tokens))
                                if hypothesized:
                                    hypothesis_elements.insert(0, element)
                                else:
                                    prefix_elements.append(element)
                                noise_block_variant = noise_mode
                                # {token, value} records: one Arrow type, so compile()/save() can store them
                                noise_block_items = [{"token": t, "value": v} for t, v in items]
                            else:
                                n_skipped_task_blocks += 1

                    if (predict_y_cfg is not None
                            and x_support.shape[0] >= int(predict_y_cfg["min_n_support"])
                            and worker_rng.random() < float(predict_y_cfg["p_present"])):
                        n_dims = x_support.shape[1]
                        if 4 + n_dims + IEEE754_SPAN_LENGTH <= budget:
                            # Prior-exactness: the held-out point is one of the ALREADY-ACCEPTED
                            # support rows (box acceptance is untouched), never an extra draw;
                            # y* is the CLEAN value -- the task supervises the function, not the
                            # noise. Full precision: no narrowing, no tail zeroing.
                            j = int(worker_rng.integers(x_support.shape[0]))
                            point = x_support[j].astype(NUMERIC_DTYPE_NP)
                            y_star = float(y_support[j].reshape(-1)[0])
                            # Placement decides WHAT the model may condition on:
                            #   suffix (after </expression>) -> the data AND the expression;
                            #   prefix (before <expression>) -> the data alone.
                            # On an UNCONDITIONED instance the encoder memory is nulled, so the
                            # suffix form becomes "evaluate this expression at x*" -- function
                            # evaluation, a well-posed task that grounds the expression tokens
                            # semantically. Only the PREFIX form would be ill-posed there (nulled
                            # memory and no expression = nothing to condition on), so the block is
                            # pinned to the suffix rather than dropped (owner ruling 2026-08-26,
                            # overturning the earlier blanket exclusion).
                            conditional = (
                                True if condition_mask_value is False
                                else bool(worker_rng.random() < float(predict_y_cfg["p_conditional"])))
                            x_support = np.delete(x_support, j, axis=0)
                            y_support = np.delete(y_support, j, axis=0)
                            y_encoder = np.delete(y_encoder, j, axis=0)
                            if outlier_mask is not None:
                                outlier_mask = np.delete(outlier_mask, j, axis=0)
                            if x_noisy is not None:
                                x_noisy = np.delete(x_noisy, j, axis=0)
                            if bars is not None:
                                bars = np.delete(bars, j, axis=0)
                            if missing is not None:
                                missing = np.delete(missing, j, axis=0)
                            block_tokens = [PREDICT_Y_START_TOKEN, POINT_START_TOKEN]
                            block_numeric = [float("nan"), float("nan")]
                            block_masked = [True, True]
                            for value in point:
                                block_tokens.append(COMPACT_CONSTANT_TOKEN)
                                block_numeric.append(float(value))
                                block_masked.append(True)
                            block_tokens += [POINT_END_TOKEN, IEEE754_START_TOKEN,
                                             *float64_to_byte_tokens(y_star),
                                             IEEE754_END_TOKEN, PREDICT_Y_END_TOKEN]
                            block_numeric += [float("nan")] * (4 + IEEE754_N_BYTES)
                            block_masked += [True, True, *[False] * IEEE754_N_BYTES, False, False]
                            budget -= len(block_tokens)
                            element = ("predict_y", block_tokens, block_numeric, block_masked,
                                       [TASK_SEGMENT_PREDICT_Y] * len(block_tokens))
                            if conditional:
                                suffix_elements.append(element)
                            else:
                                prefix_elements.append(element)
                            predict_y_draw = {"x": point.tolist(), "y": y_star, "conditional": conditional}
                        else:
                            n_skipped_task_blocks += 1

                    # <predict_constants> (owner rulings 2026-08-24): conditional on >= 1
                    # placeholder, p < 1 in both circumstances so both the plain ending and
                    # the harness-opened continuation stay in-distribution. One span per
                    # placeholder, POSITIONAL order -- the binding needs no indices, and a
                    # fixed constant is simply spelled inline in the expression instead.
                    # Loss discipline as everywhere: openers force-fed, bytes and closing
                    # tags are the model's.
                    if (placeheld_values and mask_cfg is not None
                            and condition_mask_value is not False):
                        # Same doctrine as predict_y (audit 2026-08-24): supervising
                        # constant values against a NULLED memory is a nonsense task.
                        p_block = float(mask_cfg["p_predict_constants_flagged"]
                                        if mask_mode is not None
                                        else mask_cfg["p_predict_constants_partial"])
                        if worker_rng.random() < p_block:
                            need = 2 + len(placeheld_values) * IEEE754_SPAN_LENGTH
                            if need <= budget:
                                budget -= need
                                block_tokens = [PREDICT_CONSTANTS_START_TOKEN]
                                block_numeric = [float("nan")]
                                block_masked = [True]
                                for value in placeheld_values:
                                    block_tokens += [IEEE754_START_TOKEN,
                                                     *float64_to_byte_tokens(float(value)),
                                                     IEEE754_END_TOKEN]
                                    block_numeric += [float("nan")] * IEEE754_SPAN_LENGTH
                                    block_masked += [True, *[False] * IEEE754_N_BYTES, False]
                                block_tokens.append(PREDICT_CONSTANTS_END_TOKEN)
                                block_numeric.append(float("nan"))
                                block_masked.append(False)
                                suffix_elements.append((
                                    "predict_constants", block_tokens, block_numeric, block_masked,
                                    [TASK_SEGMENT_PREDICT_CONSTANTS] * len(block_tokens)))
                                predict_constants_draw = {"values": list(placeheld_values)}
                            else:
                                n_skipped_task_blocks += 1

                    # <predict_residual>: the displacement between what was OBSERVED at a
                    # point and what the law predicts there. Four things it must NOT copy
                    # from predict_y, each of which silently ruins the task:
                    #
                    #  1. The point is NOT held out. The target is y_observed(x*) - f(x*),
                    #     and y_observed reaches the model only through the encoder. Delete
                    #     the row and the target becomes a single unobserved noise draw
                    #     whose irreducible loss is the noise entropy, forever. Kept in, the
                    #     task is "infer f from the data, report the displacement at a point
                    #     you can observe" -- and that is not a lookup, since retrieving y*
                    #     at a specific x* out of pooled set-encoder memory is real work.
                    #  2. It is DROPPED on an unconditioned instance, never suffix-pinned.
                    #     predict_y survives there because with the expression it degenerates
                    #     to function evaluation, which is well posed. The residual has no
                    #     such fallback: with nulled memory y_observed is unreachable in
                    #     BOTH placements.
                    #  3. It requires a noise mixture. Without one y_encoder IS y_clean, the
                    #     residual is identically 0.0, and the block teaches only "emit eight
                    #     zero bytes".
                    #  4. It picks from what predict_y LEFT. predict_y deletes its row above;
                    #     drawing before that would let the two race for the same point.
                    #  5. Not under errors in the law's inputs: the point is shown as observed, x_obs, but the
                    #     residual y_obs - f(x_true) differs from the computable y_obs - f(x_obs) by an unobservable
                    #     f(x_true) - f(x_obs) -- the irreducible loss of 1. (Errors on distractors are harmless.)
                    law_columns = [k for k, name in enumerate(variables[:x_support.shape[1]]) if name in set(skeleton)]
                    x_noise_on_law = x_noisy is not None and not np.array_equal(
                        x_noisy[:, law_columns], x_support[:, law_columns])
                    if (residual_cfg is not None
                            and noise_spec is not None
                            and not x_noise_on_law
                            and condition_mask_value is not False
                            and x_support.shape[0] >= int(residual_cfg["min_n_support"])
                            and worker_rng.random() < float(residual_cfg["p_present"])):
                        n_dims = x_support.shape[1]
                        # The point is shown in full, so it is one whose inputs the encoder sees in full too.
                        complete_rows = (np.arange(x_support.shape[0]) if missing is None
                                         else np.flatnonzero(~missing.any(axis=1)))
                        if 4 + n_dims + IEEE754_SPAN_LENGTH <= budget and len(complete_rows):
                            j = int(complete_rows[worker_rng.integers(len(complete_rows))])
                            # the point as the model SEES it (observed inputs under errors in x)
                            point = (x_support if x_noisy is None else x_noisy)[j].astype(NUMERIC_DTYPE_NP)
                            # Differenced in the ENCODER's dtype, so the target is exactly
                            # the displacement present in the data the model sees.
                            residual_value = float(
                                np.asarray(y_encoder[j], dtype=NUMERIC_DTYPE_NP).reshape(-1)[0]
                                - np.asarray(y_support[j], dtype=NUMERIC_DTYPE_NP).reshape(-1)[0])
                            if math.isfinite(residual_value):
                                conditional = bool(worker_rng.random() < float(residual_cfg["p_conditional"]))
                                block_tokens = [PREDICT_RESIDUAL_START_TOKEN, POINT_START_TOKEN]
                                block_numeric = [float("nan"), float("nan")]
                                block_masked = [True, True]
                                for value in point:
                                    block_tokens.append(COMPACT_CONSTANT_TOKEN)
                                    block_numeric.append(float(value))
                                    block_masked.append(True)
                                block_tokens += [POINT_END_TOKEN, IEEE754_START_TOKEN,
                                                 *float64_to_byte_tokens(residual_value),
                                                 IEEE754_END_TOKEN, PREDICT_RESIDUAL_END_TOKEN]
                                block_numeric += [float("nan")] * (4 + IEEE754_N_BYTES)
                                block_masked += [True, True, *[False] * IEEE754_N_BYTES, False, False]
                                budget -= len(block_tokens)
                                element = ("predict_residual", block_tokens, block_numeric, block_masked,
                                           [TASK_SEGMENT_PREDICT_RESIDUAL] * len(block_tokens))
                                if conditional:
                                    suffix_elements.append(element)
                                else:
                                    prefix_elements.append(element)
                                residual_draw = {"x": point.tolist(), "residual": residual_value,
                                                 "conditional": conditional}
                        else:
                            n_skipped_task_blocks += 1

                    if len(prefix_elements) > 1:
                        prefix_elements = [prefix_elements[int(k)]
                                           for k in worker_rng.permutation(len(prefix_elements))]
                    if hypothesis_elements:
                        # THE BOUNDARY (owner ruling 2026-08-27). Everything before it is
                        # given -- fixed, compact, harness-owned -- and may not recur after
                        # it; everything after it is the model's, spelled in bits. It is a
                        # marker of its own, not part of any block, so it carries no task
                        # segment: with a second hypothesizable property the flag is uttered
                        # ONCE and licenses the whole run that follows.
                        prefix_elements.append(("hypothesize", [HYPOTHESIS_TOKEN], [float("nan")],
                                                [True], [TASK_SEGMENT_EXPRESSION]))
                        prefix_elements.extend(hypothesis_elements)
                    if len(suffix_elements) > 1 and worker_rng.random() < 0.5:
                        suffix_elements.reverse()
                    block_order = {"prefix": [e[0] for e in prefix_elements],
                                   "suffix": [e[0] for e in suffix_elements]}

                    prefix_tokens = [t for e in prefix_elements for t in e[1]]
                    prefix_numeric = [v for e in prefix_elements for v in e[2]]
                    prefix_masked = [m for e in prefix_elements for m in e[3]]
                    prefix_segments = [g for e in prefix_elements for g in e[4]]
                    suffix_tokens = [t for e in suffix_elements for t in e[1]]
                    suffix_numeric = [v for e in suffix_elements for v in e[2]]
                    suffix_masked = [m for e in suffix_elements for m in e[3]]
                    suffix_segments = [g for e in suffix_elements for g in e[4]]

                    if prefix_tokens or suffix_tokens or partial_instance:
                        base_numeric = (body_numeric if body_numeric is not None
                                        else [float("nan")] * len(tokens_to_encode))
                        # Flag-dependent placeholder loss (owner ruling): under a flag the
                        # pattern is policy-determined and the placeholders stay
                        # supervised; in a partial instance they are a random harness
                        # draw the model cannot predict -- context-only, loss-masked.
                        body_masked = ([token == MASKED_CONSTANT_TOKEN for token in tokens_to_encode]
                                       if partial_instance else [False] * len(tokens_to_encode))
                        task_mask = [False, *prefix_masked, *body_masked,
                                     *suffix_masked, False]
                        task_segments = [0, *prefix_segments, *[0] * len(tokens_to_encode),
                                         *suffix_segments, 0]
                        tokens_to_encode = [*prefix_tokens, *tokens_to_encode, *suffix_tokens]
                        body_numeric = [*prefix_numeric, *base_numeric, *suffix_numeric]

                # Numeric channel aligned with the FINAL input_ids ([<bos>, ..., <eos>]): values
                # only at compact <float> positions; merged downstream by ensure_numeric_channel.
                input_num = None if body_numeric is None else [float("nan"), *body_numeric, float("nan")]

                body_ids = tokenizer.encode(tokens_to_encode, oov=tokenizer_oov)
                input_ids = [bos_token_id, *body_ids, eos_token_id]
                if len(input_ids) > max_seq_len and numeral_format:
                    raise ValueError(
                        f"a training sequence of {len(input_ids)} tokens exceeds max_seq_len {max_seq_len}; the "
                        f"integer-fraction format never truncates (raise decoder_max_seq_len): {tokens_to_encode!r}")
                if len(input_ids) > max_seq_len:
                    if truncation_cuts_ieee754_span(
                            input_ids, max_seq_len, ieee754_start_id, ieee754_end_id):
                        # Truncation must never cut inside an <ieee754> span: drop the
                        # instance (like other rejected samples) and count it.
                        n_dropped_truncation += 1
                        continue
                    input_ids = input_ids[:max_seq_len]
                    input_ids[-1] = eos_token_id
                    if input_num is not None:
                        input_num = input_num[:max_seq_len]
                        input_num[-1] = float("nan")
                    # The task channels track input_ids (audit 2026-08-24: they were
                    # stored at pre-truncation length and silently clipped downstream).
                    if task_mask is not None:
                        task_mask = task_mask[:max_seq_len]
                        task_mask[-1] = False
                    if task_segments is not None:
                        task_segments = task_segments[:max_seq_len]
                        task_segments[-1] = 0

                metadata = {
                    "skeleton": skeleton,
                    "skeleton_hash": tuple(skeleton),
                    "expression": expression,
                    "n_support": int(x_support.shape[0]),
                }
                if isinstance(problem.noise, dict):
                    metadata["noise"] = problem.noise
                if units_cfg is not None:
                    # Present on EVERY instance of a units run (the batch's metadata fields are read
                    # from the first instance's keys): None = identity units.
                    metadata["units"] = units_meta
                if distractor_cfg is not None:
                    # Present on every instance of a distractor run: None = every unused column zeroed.
                    metadata["distractors"] = distractor_meta
                # First-class optional condition (CFG): ONLY when enabled (prob > 0), mark this
                # example conditioned (True, prob 1 - unconditional_prob) or unconditioned (False).
                # The key is emitted iff the feature is active, so condition_mask present <=> feature
                # on -> existing runs (prob 0) are byte-identical and the model never sees a mask.
                # Flows into the batch via `metadata_fields` (data.py) and routes to `null_memory`
                # in the model when False. Per-worker RNG is seeded at worker start.
                if condition_mask_value is not None:
                    metadata["condition_mask"] = condition_mask_value

                # Task-block metadata: keys present <=> feature configured (T0 contract), and
                # UNIFORM across the batch (the consumer builds columns from entry 0's keys).
                if task_blocks_on:
                    metadata["task_mask"] = (task_mask if task_mask is not None
                                             else [False] * len(input_ids))
                    # 0 = expression/other, 1 = complexity, 2 = predict_y, 3 = predict_constants,
                    # 4 = predict_residual: the per-position
                    # channel the trainer splits the CE by (per-task wandb curves).
                    metadata["task_segments"] = (task_segments if task_segments is not None
                                                 else [0] * len(input_ids))
                if complexity_cfg is not None:
                    metadata["complexity_mu"] = None if complexity_draw is None else complexity_draw["mu"]
                    metadata["complexity_variant"] = None if complexity_draw is None else complexity_draw["variant"]
                    if complexity_cfg.get("spread") is not None:
                        metadata["complexity_stated"] = None if complexity_draw is None else complexity_draw.get("stated")
                        metadata["complexity_sigma"] = None if complexity_draw is None else complexity_draw.get("sigma")
                        metadata["complexity_low"] = None if complexity_draw is None else complexity_draw.get("low")
                        metadata["complexity_high"] = None if complexity_draw is None else complexity_draw.get("high")
                if noise_cfg is not None:
                    metadata["noise_block_variant"] = noise_block_variant
                    metadata["noise_block_items"] = noise_block_items
                if predict_y_cfg is not None:
                    metadata["predict_y"] = predict_y_draw
                if residual_cfg is not None:
                    metadata["predict_residual"] = residual_draw
                if mask_cfg is not None:
                    metadata["mask_mode"] = mask_mode
                    metadata["n_placeholders"] = int(sum(
                        1 for token_id in input_ids if token_id == masked_constant_id))
                    metadata["predict_constants"] = predict_constants_draw
                if task_blocks_on:
                    metadata["block_order"] = (block_order if block_order is not None
                                               else {"prefix": [], "suffix": []})

                # Mixed representation only (key present <=> feature on, like condition_mask):
                # the per-token numeric channel computed during serialization. AUTHORITATIVE:
                # ensure_numeric_channel passes it through verbatim (audit 2026-08-24 -- a
                # recompute would put ground-truth values at masked placeholder positions).
                if input_num is not None:
                    metadata["input_num"] = input_num

                x_encoder = x_support if x_noisy is None else x_noisy
                if absent_as_nan:
                    # Every input the encoder does not know is NaN: unused columns (also past the catalog's
                    # variables), absent bars, missing values with their bars.
                    x_encoder, bars = encoder_view(x_encoder, bars, visible_columns, missing)
                    x_tensors_batch[i, : x_encoder.shape[0], :] = np.nan
                    if missing is not None:
                        missing_counts["n_missing_instances"] += 1
                        missing_counts["n_missing_values"] += int(missing.sum())
                x_tensors_batch[i, : x_encoder.shape[0], : x_encoder.shape[1]] = x_encoder
                x_tensors_batch[i, x_encoder.shape[0]:, :] = 0
                if err_tensors_batch is not None:
                    err_tensors_batch[i] = np.nan
                    if bars is not None:
                        err_tensors_batch[i, : bars.shape[0]] = bars

                y_tensors_batch[i, : y_encoder.shape[0], : y_encoder.shape[1]] = y_encoder
                y_tensors_batch[i, y_encoder.shape[0]:, :] = 0

                outlier_mask_batch[i, : y_encoder.shape[0]] = (
                    outlier_mask.reshape(-1).astype(np.float32) if outlier_mask is not None else 0)
                outlier_mask_batch[i, y_encoder.shape[0]:] = 0

                # The residual the model would have to explain: observed minus truth, in the
                # dtype the encoder actually reads (v25: binary64). Differencing in the ENCODER's
                # dtype -- not a wider one -- is the point: the target is exactly the displacement
                # present in the data the model sees, cancellation and all. See y_encoder above
                # for why the clean array stays local.
                residual_batch[i, : y_encoder.shape[0]] = (
                    y_encoder.reshape(-1).astype(NUMERIC_DTYPE_NP)
                    - y_support.reshape(-1).astype(NUMERIC_DTYPE_NP))
                residual_batch[i, y_encoder.shape[0]:] = 0

                data_attn_mask_batch[i, : x_support.shape[0]] = 1
                data_attn_mask_batch[i, x_support.shape[0]:] = 0

                input_ids_batch[i, :] = tokenizer["<pad>"]
                input_ids_batch[i, : len(input_ids)] = input_ids

                constants_batch.append(literals)
                metadata_batch.append(metadata)
                if preprocessed_batch is not None and preprocessor is not None:
                    instance = {
                        "input_ids": list(input_ids),
                        "skeletons": list(metadata.get("skeleton", [])),
                    }
                    preprocessed_batch.append(preprocessor._format_single(instance))

                i += 1
            payload: dict[str, Any] = {"metadata": metadata_batch, "constants": constants_batch}
            if task_blocks_on:
                payload["n_skipped_task_blocks"] = n_skipped_task_blocks
            if preprocessed_batch is not None:
                payload["preprocessed"] = preprocessed_batch
            # Instances dropped because truncation would have cut inside an <ieee754> span
            # while filling THIS batch.
            payload["n_dropped_truncation"] = n_dropped_truncation
            if units_cfg is not None:
                for status, count in units_counts.items():
                    payload[f"n_units_{status}"] = count
                payload["n_units_redraws"] = units_redraws
            if distractor_cfg is not None:
                payload.update(distractor_counts)
            if missing_cfg is not None:
                payload.update(missing_counts)
            if numeral_format:
                # Structural numbers the format has no exact spelling for, written <constant> in THIS batch.
                payload["n_numerals_out_of_set"] = n_numerals_out_of_set
            if tagged_targets:
                # Instances whose tagged canonicalization folded a degenerate sub-expression
                # to a non-finite spelling while filling THIS batch (tagged targets only).
                payload["n_dropped_nonfinite"] = n_dropped_nonfinite
            result_queue.put((slot_idx, payload))
    except Exception as exc:  # noqa: BLE001 - a dead worker must not become a silent hang
        # Without this the loop was `try: while True: ... finally: shm.close()` with NO except.
        # Any raise from serialization killed the worker, and the pool then blocked forever in
        # FlashANSRDataset.get_completed_slot() with no error message anywhere -- indistinguishable
        # from slow generation. Report the slot as failed so the consumer sees a cause, then let
        # the worker die; the pool's own supervision decides what to do about a missing producer.
        import traceback
        try:
            result_queue.put((slot_idx, {
                "worker_error": f"{type(exc).__name__}: {exc}",
                "worker_traceback": traceback.format_exc(),
            }))
        except Exception:  # noqa: BLE001 - the slot index may not exist yet; nothing left to do
            pass
        raise
    finally:
        for shm in shms.values():
            shm.close()
