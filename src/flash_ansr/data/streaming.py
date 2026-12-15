"""Shared-memory streaming of procedurally generated training samples."""

import math
import multiprocessing as mp
import signal
import warnings
from dataclasses import dataclass, replace
from multiprocessing import shared_memory
from multiprocessing.process import BaseProcess
from typing import Any, Callable, Literal, Sequence

import numpy as np

from symbolic_data import ProblemSource

from simplipy.utils import substitute_constants
from symbolic_data.token_ops import tagged_canonical

from flash_ansr.data.fixed_set import FixedShare, example_rng, load_share
from flash_ansr.data.holdout_family import holdout_family_error
from flash_ansr.data.serialization import (
    COMPACT_CONSTANT_TOKEN,
    COMPLEXITY_END_TOKEN,
    COMPLEXITY_RANGE_TOKEN,
    COMPLEXITY_START_TOKEN,
    serialize_numeral_tokens,
)
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils.cpus import available_cores
from flash_ansr.utils.numeric import NUMERIC_DTYPE_NP
from flash_ansr.utils import numerals
from flash_ansr.utils.skeleton import (
    NonFiniteExpressionError, fittable_slots, literal_numerals, literal_site_roles, mask_literals_positional,
    numeral_value)
from flash_ansr.utils.tensor_ops import mask_unused_variable_columns
from flash_ansr.data.error_bars import problem_bars, rescale_bars
from flash_ansr.data.missing_values import draw_missing, encoder_view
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


#: The placeholder counters' reasons: symbolic-data's placeholder for an entry that exhausted its realization trials,
#: and every other reason (an entry that raised a permanent catalog error, whose message names it).
PLACEHOLDER_REASONS = ("max_trials_exhausted", "entry_error")

#: The exact format's per-batch counters (flash_ansr.utils.numerals): fittable literal sites written as their values,
#: fittable sites written <constant>, and among those the sites SimpliPy writes with pi factored out.
NUMBER_VALUE_COUNTER_KEYS = ("n_fittable_values", "n_fittable_placeholders", "n_fittable_pi")

#: What the stream does with a problem whose training sequence is longer than ``max_seq_len``: ``raise`` (the
#: default) stops the stream; ``redraw`` drops the whole problem, draws the next one and counts it in
#: ``n_overlong_redrawn``. A sequence is never truncated.
OVERLONG_MODES = ("raise", "redraw")


def write_target(engine: Any, problem: Any, mode: Any) -> "tuple[list[str], list[str], list[str], list[float], list[Any]]":
    """The stream's target for one realized problem: its concrete expression, the tagged canonical form of it (in the
    catalog's target canon ``mode``), the positional skeleton of that form with its literal values, and each literal
    site's numeral. Raises ``NonFiniteExpressionError`` when the tagged form is not finite; the stream drops such a
    problem (and the fixed-set build drops it by name).

    The tagged canonical differs STRUCTURALLY from the prefix canonical (rational literal spellings, negative exponents
    absorbed into pow, negation distributed into <sub> sections); see symbolic_data.token_ops.tagged_canonical.
    np.pi and np.e stay symbolic tokens; every NUMERIC literal is extracted and spelled by its role."""
    expression = substitute_constants(list(problem.skeleton), values=list(problem.constants), inplace=False)
    target_expression = tagged_canonical(engine, expression, mode=mode)
    skeleton, literal_values = mask_literals_positional(engine, target_expression, keep_specials=True)
    site_numerals = literal_numerals(engine, target_expression, keep_specials=True)
    return expression, target_expression, skeleton, literal_values, site_numerals


def target_numerals(engine: Any, target_expression: Sequence[str], site_numerals: Sequence[str],
                    literals: Sequence[float], constants_format: str, mode: Any = None,
                    counts: dict[str, int] | None = None) -> list[str | None]:
    """Per literal site of a target, the numeral to spell, or ``None`` for ``<constant>``
    (:func:`flash_ansr.data.serialization.serialize_numeral_tokens` takes the list).

    simplipy's ``mask_fittable`` decides per site. A structural number is spelled from the numeral SimpliPy wrote
    (exact; a float would not tell 1/3 from 0.3333...). A fittable number is ``<constant>`` in the integer-fraction
    format; in the exact format it is written as its value iff SimpliPy's own ``number_form`` keeps it exact at the
    site's place, in ``mode``, the mode the target was canonicalized in. Its value is the numeral's, re-valued by
    the change of units the literal took (``literals`` holds the values the data follows). ``counts`` gathers
    :data:`NUMBER_VALUE_COUNTER_KEYS`.
    """
    exact_format = constants_format == numerals.EXACT_FORMAT
    fittable = fittable_slots(engine, list(target_expression))
    if not len(fittable) == len(site_numerals) == len(literals):
        raise ValueError(f"literal slots misaligned: {len(fittable)} fittable flags, "
                         f"{len(site_numerals)} numerals, {len(literals)} values in {target_expression!r}")
    counts = dict.fromkeys(NUMBER_VALUE_COUNTER_KEYS, 0) if counts is None else counts
    roles = literal_site_roles(engine, list(target_expression)) if exact_format else None
    spelled: list[str | None] = []
    for slot, (numeral, is_fittable, value) in enumerate(zip(site_numerals, fittable, literals)):
        if is_fittable:
            if roles is None:
                spelled.append(None)
                continue
            exact = numerals.site_value(numeral, float(value))
            form = None if exact is None else numerals.number_form(engine, exact, roles[slot], mode)
            if exact is not None and form == "exact":
                spelled.append(numerals.fraction_numeral(exact))
                counts["n_fittable_values"] += 1
            else:
                spelled.append(None)
                counts["n_fittable_placeholders"] += 1
                counts["n_fittable_pi"] += int(form == "pi")
            continue
        # A structural literal is a pure number: the units change never re-values it. If it did, the spelled
        # numeral would state a value the data does not follow.
        stated = numeral_value(numeral)
        if stated is None or stated != float(value):
            raise ValueError(f"structural literal {numeral!r} now holds {float(value)!r}: a change "
                             f"of units re-valued a pure number in {target_expression!r}")
        spelled.append(numeral)
    return spelled


def placeholder_counter_keys(catalog: object) -> list[str]:
    """The stream counters for skipped placeholders: problems the source could not realize (symbolic-data's
    placeholder protocol), which the worker skips. ``n_placeholders_skipped`` counts them; the ``reason`` keys split
    that count by :data:`PLACEHOLDER_REASONS`. A placeholder that names its skeleton (a generated entry's does; a
    declarative entry's names none) also counts once under each catalog operator its skeleton holds, so the per-operator counts
    overlap and do not sum to the total; one that names none counts under ``placeholders_skipped_unnamed``. The keys
    are fixed by the catalog, so every batch reports the same keys, zeros included."""
    operators = sorted(getattr(catalog, "operator_weights", None) or {})
    return ["n_placeholders_skipped",
            *(f"placeholders_skipped_reason/{reason}" for reason in PLACEHOLDER_REASONS),
            "placeholders_skipped_unnamed",
            *(f"placeholders_skipped_op/{operator}" for operator in operators)]


def count_placeholder(counts: dict[str, int], problem: Any) -> None:
    """Add one skipped placeholder to ``counts`` (keyed by :func:`placeholder_counter_keys`)."""
    counts["n_placeholders_skipped"] += 1
    reason = "max_trials_exhausted" if problem.placeholder_reason == "max_trials_exhausted" else "entry_error"
    counts[f"placeholders_skipped_reason/{reason}"] += 1
    if problem.skeleton is None:
        counts["placeholders_skipped_unnamed"] += 1
        return
    for token in set(problem.skeleton):
        key = f"placeholders_skipped_op/{token}"
        if key in counts:
            counts[key] += 1


def draw_condition_mask(rng: np.random.Generator, condition_dropout: float) -> bool:
    """One per-instance condition-dropout draw (e.g. 10% condition dropout).

    Returns ``True`` (conditioned: keep the (X, y) data) with probability
    ``1 - condition_dropout`` and ``False`` (dropped: the model must predict
    unconditionally) with probability ``condition_dropout``. In the current
    cross-attention architecture a ``False`` routes the example to the learned
    ``null_memory`` (see FlashANSRModel.forward's condition_mask); under a
    self-attn-only decoder this becomes SPAN OMISSION -- the data tokens are
    literally omitted from the sequence -- the cleaner formulation of the same dropout.

    Extracted as a seam so the draw is unit-testable with a seeded ``rng`` (rate and
    determinism); the streaming worker drives it with its own per-worker rng.
    """
    return bool(rng.random() >= condition_dropout)


@dataclass
class WorkerConfig:
    """Configuration passed to worker processes generating samples."""
    source_config: dict[str, Any]
    tokenizer: Tokenizer
    n_per_equation: int
    batch_size: int
    tokenizer_oov: Literal["unk", "raise"]
    max_seq_len: int
    unconditional_prob: float = 0.0
    complexity_block: dict[str, Any] | None = None
    units_block: dict[str, Any] | None = None
    distractor_block: dict[str, Any] | None = None
    error_bars: bool = False
    missing_values: dict[str, float] | None = None
    #: :data:`OVERLONG_MODES`: what a sequence longer than ``max_seq_len`` does.
    overlong: str = "raise"
    #: ``(seed, worker index)`` for a reproducible stream; ``None`` draws fresh entropy.
    seed: tuple[int, int] | None = None
    #: The worker's index in its pool, reported with each batch it fills (diagnostics).
    index: int = 0
    #: A fixed set's share (flash_ansr.data.fixed_set): the worker serves exactly these file entries, in the batches
    #: its jobs name, instead of drawing from the source.
    fixed_share: FixedShare | None = None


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
        complexity_block: dict[str, Any] | None = None,
        units_block: dict[str, Any] | None = None,
        distractor_block: dict[str, Any] | None = None,
        error_bars: bool = False,
        missing_values: dict[str, float] | None = None,
        overlong: str = "raise",
    ) -> None:
        self.source = source
        self.tokenizer = tokenizer
        self.complexity_block = complexity_block
        self.units_block = units_block
        self.distractor_block = distractor_block
        # Error bars: per point, the lower and upper bar of every input column and of y, NaN where a
        # coordinate carries none (flash_ansr.data.error_bars). Emitted only when on: the buffer doubles the data's.
        self.error_bars = bool(error_bars)
        # Absent inputs and the missing-value prior (flash_ansr.data.missing_values): applied to the encoder's copy
        # of the inputs only, when the buffer is written; every target is computed from the complete data.
        self.missing_values = missing_values
        self.overlong = overlong

        self._shms: dict[str, shared_memory.SharedMemory] = {}
        self.buffers: dict[str, np.ndarray] = {}
        self._work_queue: mp.Queue | None = None
        #: The queue each worker reads: the shared work queue, or the worker's own for a fixed set.
        self._worker_queues: list[mp.Queue] = []
        self._result_queue: mp.Queue | None = None
        self._available_slots_queue: mp.Queue | None = None
        self._workers: list[BaseProcess] = []
        self._num_workers = 0
        self.pool_size = 0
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
        unconditional_prob: float = 0.0,
        seed: int | None = None,
        fixed_shares: Sequence[FixedShare] | None = None,
    ) -> None:
        """Allocate shared buffers and spin up producer workers (worker ``i`` seeded ``(seed, i)`` when given).

        With ``fixed_shares`` (one per worker), worker ``i`` serves share ``i`` of a fixed set and reads jobs from its
        own queue (:meth:`submit_share_job`)."""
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
            "unconditional_prob": unconditional_prob,
            "seed": seed,
            "fixed_shares": None if fixed_shares is None else tuple(fixed_shares),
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

        self._num_workers = available_cores() if num_workers is None else num_workers
        if fixed_shares is not None and len(fixed_shares) != self._num_workers:
            raise ValueError(f"{len(fixed_shares)} fixed-set shares for {self._num_workers} workers")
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
        self._worker_queues = ([self._work_queue] * self._num_workers if fixed_shares is None
                               else [_MP.Queue() for _ in range(self._num_workers)])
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
            n_per_equation=n_per_equation,
            batch_size=batch_size,
            tokenizer_oov=tokenizer_oov,
            max_seq_len=max_seq_len,
            unconditional_prob=unconditional_prob,
            complexity_block=self.complexity_block,
            units_block=self.units_block,
            distractor_block=self.distractor_block,
            error_bars=self.error_bars,
            missing_values=self.missing_values,
            overlong=self.overlong,
        )

        self._workers = []
        for index in range(self._num_workers):
            config = replace(worker_config, index=index) if seed is None else replace(
                worker_config, index=index, seed=(seed, index))
            if fixed_shares is not None:
                config = replace(config, fixed_share=fixed_shares[index])
            process = _MP.Process(
                target=_producer_worker,
                args=(self._worker_queues[index], self._result_queue, shm_configs, config),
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
            for queue in self._worker_queues:   # one stop per worker, on the queue it reads
                queue.put(None)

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
            self._worker_queues = []
            self._result_queue = None
            self._available_slots_queue = None
            self._workers.clear()
            self._num_workers = 0
            self.pool_size = 0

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

    def submit_share_job(self, slot_idx: int, worker: int, indices: Sequence[int]) -> None:
        """Queue a fixed-set job: worker ``worker`` fills slot ``slot_idx`` with exactly the file entries ``indices``
        of its share, in that order."""
        if not self._worker_queues:
            raise RuntimeError("Multiprocessing resources are not properly initialized.")
        self._worker_queues[worker].put((slot_idx, tuple(int(i) for i in indices)))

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
    batch_size = worker_config.batch_size
    tokenizer_oov = worker_config.tokenizer_oov
    max_seq_len = worker_config.max_seq_len
    unconditional_prob = worker_config.unconditional_prob

    # Each worker builds its own ProblemSource (and thus its own catalog/engine) from the picklable
    # config, driven by this worker's rng. `catalog` is reused for the engine and the variables.
    source = ProblemSource(worker_config.source_config, rng=worker_rng)
    catalog = source.catalog
    # The worker's own catalog gets the same holdout-family check as the parent's (FlashANSRDataset.from_config).
    # A mismatch is raised inside the job loop, once a slot is held, so it reaches the consumer as a worker_error
    # instead of a producer that dies before its first slot.
    holdout_family_mismatch = holdout_family_error(worker_config.source_config.get("catalog"), catalog,
                                                   where="streaming worker")
    simplipy_engine = catalog.simplipy_engine
    variables = catalog.variables
    # A fixed set: this worker's share of the file, loaded here; an error is raised inside the job loop (like the
    # holdout mismatch above), so it reaches the consumer as a worker_error.
    fixed_share = worker_config.fixed_share
    fixed_problems: dict[int, Any] = {}
    fixed_error: Exception | None = None
    if fixed_share is not None:
        try:
            fixed_problems = load_share(fixed_share)
        except Exception as exc:  # noqa: BLE001 - reported with the first job
            fixed_error = exc

    bos_token_id = tokenizer["<bos>"]
    eos_token_id = tokenizer["<eos>"]
    has_expression_wrappers = "<expression>" in tokenizer and "</expression>" in tokenizer

    # Targets are written in the integer-fraction format (flash_ansr.utils.numerals): every target is the masked
    # form, fittable literals as <constant> and structural numbers as integer tokens; a CALLER-supplied number is a
    # compact <float> (value on the numeric channel). A sequence must fit max_seq_len whole (no truncation of any
    # kind; an overlong one is an error, not a filter).
    # Targets are the engine's TAGGED CANONICAL output (contract A3), produced by simplify IN the tagged dialect per
    # problem (literals fold canonically, so it cannot be cached per skeleton).
    # The tagged canonicalization runs in the catalog's CONFIGURED target canon: a corpus whose prefix targets are
    # permissive-canonical is permissive-canonical in the tagged dialect too. Catalogs without the knob
    # (curated pools) resolve to None = the engine's default mode, the historical call.
    tagged_canon_mode = _tagged_canonical_mode(catalog)
    # The vocabulary's constants format (flash_ansr.utils.numerals) decides how a fittable literal is written: always
    # <constant> in the integer-fraction format; in the exact format as its value where SimpliPy keeps it exact.
    constants_format = tokenizer.constants_format or numerals.CONSTANTS_FORMAT
    exact_format = constants_format == numerals.EXACT_FORMAT
    # The task block: the stated <complexity> (validated at dataset init: wrapper and block tokens present).
    # It is given, not predicted: every position of it is loss-masked (task_mask True).
    complexity_cfg = worker_config.complexity_block
    # Units augmentation (flash_ansr.data.units): a change of units along the law's own dimensional
    # symmetry, applied to the data and the target's literal VALUES after the u-space draw (noise and
    # outliers included) and before unused columns are zeroed; the target's tokens never change. A re-valued
    # target is re-checked against the catalog's holdout pools (see flash_ansr.data.units).
    units_cfg = worker_config.units_block
    # Distractors (flash_ansr.data.distractors): some unused columns keep their drawn
    # values instead of being zeroed; on a unit-changed instance each borrows a used variable's power of two.
    distractor_cfg = worker_config.distractor_block
    # Absent inputs and missing values (flash_ansr.data.missing_values): only the encoder's copy changes.
    missing_cfg = worker_config.missing_values
    variable_set = set(variables)
    held_out_fn: Callable[[list[str]], bool] | None = None
    if units_cfg is not None and hasattr(catalog, "is_held_out"):
        def _held_out(tokens: list[str]) -> bool:
            return bool(catalog.is_held_out(list(simplipy_engine.to_prefix(list(tokens))), [],
                                            assume_canonical=False))
        held_out_fn = _held_out
    noise_spec = getattr(source, "noise_spec", None)
    task_blocks_on = complexity_cfg is not None
    placeholder_keys = placeholder_counter_keys(catalog)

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

    shms = {name: shared_memory.SharedMemory(name=cfg["name"]) for name, cfg in shm_configs.items()}
    pools = {name: np.ndarray(cfg["shape"], dtype=cfg["dtype"], buffer=shms[name].buf) for name, cfg in shm_configs.items()}

    # One source iterator for the worker's lifetime: the source yields ready Problems (handling
    # skeleton sampling + support sampling internally, with the per-sample support size drawn from
    # the catalog's prior). Consecutive problems share a skeleton when problems_per_expression > 1.
    # The structure x shape noise model asks which columns an instance will show BEFORE it draws the noise, so that
    # errors in x and the y noise's `input` structure fall on visible columns only, used and distractor alike
    # (exchangeable: noise must not tell the two apart). The distractor choice is made there, once.
    if getattr(noise_spec, "structure", None) is not None and hasattr(source, "observed_columns"):
        source.observed_columns = ObservedColumns(distractor_cfg)
    problem_iter = iter(source)

    try:
        while True:
            job = work_queue.get()
            if job is None:
                break

            # A stream job's n_support is IGNORED: the source config (`n_support: prior`) governs the per-sample
            # support size. A fixed-set job names the file entries to serve instead.
            slot_idx, job_entries = job
            if holdout_family_mismatch is not None:
                raise holdout_family_mismatch
            if fixed_error is not None:
                raise fixed_error
            entries: tuple[int, ...] = tuple(job_entries) if fixed_share is not None else ()
            n_rows = len(entries) if fixed_share is not None else batch_size
            cursor = 0

            x_tensors_batch = pools["x_tensors"][slot_idx]
            y_tensors_batch = pools["y_tensors"][slot_idx]
            data_attn_mask_batch = pools["data_attn_mask"][slot_idx]
            outlier_mask_batch = pools["outlier_mask"][slot_idx]
            err_tensors_batch = pools["err_tensors"][slot_idx] if worker_config.error_bars else None
            input_ids_batch = pools["input_ids"][slot_idx]

            constants_batch = []
            metadata_batch = []
            n_dropped_nonfinite = 0
            n_numerals_out_of_set = 0
            value_counts = dict.fromkeys(NUMBER_VALUE_COUNTER_KEYS, 0)
            n_overlong_redrawn = 0
            n_skipped_task_blocks = 0
            units_counts = {status: 0 for status in UNITS_STATUSES}
            units_redraws = 0
            distractor_counts = {"n_distractor_instances": 0, "n_distractor_columns": 0,
                                 "n_distractor_scale_fallbacks": 0}
            missing_counts = {"n_missing_instances": 0, "n_missing_values": 0}
            placeholder_counts = dict.fromkeys(placeholder_keys, 0)

            i = 0
            while i < n_rows:
                if fixed_share is not None:
                    # Every entry of a fixed set is served: one the stream would drop is an error, never a skip.
                    if cursor > i:
                        dropped = entries[cursor - 1]
                        raise RuntimeError(
                            f"fixed-set entry {dropped} (skeleton {fixed_problems[dropped].skeleton}) was dropped by "
                            "the stream, as a placeholder or as a target it cannot write. scripts/build_val_file.py "
                            "drops those at build time, so this file was not built against this stream.")
                    problem = fixed_problems[entries[cursor]]
                    # The worker's own draws for this entry, the same for every worker, rank and pass.
                    rng = example_rng(fixed_share.seed, entries[cursor])
                    cursor += 1
                else:
                    problem = next(problem_iter)
                    rng = worker_rng
                if problem.is_placeholder:
                    count_placeholder(placeholder_counts, problem)
                    continue

                x_support = problem.x_support
                y_support = problem.y_support
                # The encoder fits what a model would OBSERVE: the noisy targets (identical
                # to the clean ones whenever the source ran without a noise spec). The clean
                # y_support stays local for tasks that must not learn the noise.
                y_encoder = problem.y_support_noisy
                outlier_mask = problem.outlier_mask_support
                # Errors in x (structure x shape noise model): the encoder sees the OBSERVED inputs, while the clean
                # x_support stays the inputs the clean y belongs to (the units check). None <=> x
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
                try:
                    expression, target_expression, skeleton, literal_values, site_numerals = write_target(
                        simplipy_engine, problem, tagged_canon_mode)
                except NonFiniteExpressionError:
                    # Minted by OUR tagged simplify call (the producer validated the
                    # prefix form finite), so this is candidate-direction semantics:
                    # drop the instance and count it.
                    n_dropped_nonfinite += 1
                    continue
                literals = np.asarray(literal_values, dtype=NUMERIC_DTYPE_NP)

                units_meta: dict[str, Any] | None = None
                if units_cfg is not None:
                    units_result = apply_units(
                        engine=simplipy_engine, target_tokens=target_expression, literals=literals,
                        x_support=x_support, y_support=y_support, y_encoder=y_encoder, variables=variables,
                        rng=rng, cfg=units_cfg, is_held_out=held_out_fn)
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
                            rng=rng, unit_z=None if units_meta is None else units_meta["z"])
                    else:
                        distractors = draw_distractors(
                            x_support=x_support, variables=variables, used=used_variables, rng=rng,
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
                    padding="zero",
                    keep=kept,
                )
                if bars is not None:
                    # a zeroed column carries no bar: the model must not see a bar on a column that is not there
                    visible = {token for token in skeleton if token in variable_set} | set(kept)
                    for k, name in enumerate(variables):
                        if name not in visible:
                            bars[:, k] = np.nan

                # The columns the encoder sees (the law's own and its distractors) and, with the missing-value
                # prior, which of their values it does not see. Drawn here, on the complete rows.
                missing: np.ndarray | None = None
                shown = {token for token in skeleton if token in variable_set} | set(kept)
                visible_columns = [k for k, name in enumerate(variables[:x_support.shape[1]]) if name in shown]
                if missing_cfg is not None:
                    missing = draw_missing(x_support.shape[0], x_support.shape[1], visible_columns, rng,
                                           missing_cfg)

                # Drawn BEFORE the task blocks, so a seeded stream draws in the same order.
                condition_mask_value: bool | None = None
                if unconditional_prob > 0.0:
                    condition_mask_value = draw_condition_mask(rng, unconditional_prob)

                # The target's numbers in the vocabulary's constants format (target_numerals).
                problem_value_counts = dict.fromkeys(NUMBER_VALUE_COUNTER_KEYS, 0)
                spelled_numerals = target_numerals(simplipy_engine, target_expression, site_numerals, literals,
                                                   constants_format, tagged_canon_mode, problem_value_counts)
                serialized_tokens, body_numeric, n_out_of_set = serialize_numeral_tokens(
                    skeleton, spelled_numerals, constants_format)
                n_numerals_out_of_set += n_out_of_set
                tokens_to_encode = serialized_tokens
                if has_expression_wrappers:
                    tokens_to_encode = ["<expression>", *tokens_to_encode, "</expression>"]
                    if body_numeric is not None:
                        body_numeric = [float("nan"), *body_numeric, float("nan")]

                # ---- the stated complexity -------------------------------------------------
                # Attached only within the sequence budget: an over-budget block is SKIPPED
                # (counted, never silent) rather than dropping the instance, so the block
                # adds ZERO truncation pressure.
                complexity_draw: dict[str, Any] | None = None
                task_mask: list[bool] | None = None
                task_segments: list[int] | None = None
                block_order: dict[str, list[str]] | None = None
                if task_blocks_on:
                    budget = max_seq_len - (len(tokens_to_encode) + 2)  # <bos> ... <eos>
                    # Blocks are built as ELEMENTS and assembled at the end: the prefix elements are
                    # PERMUTED per instance so none welds to a position. The drawn order is recorded in
                    # metadata. element = (name, tokens, numeric, masked, segments)
                    prefix_elements: list[tuple] = []

                    with_complexity = False
                    if complexity_cfg is not None:
                        # One instance draw (prior pinned in the config): stated or absent.
                        with_complexity = bool(rng.random() < float(complexity_cfg["p_present"]))
                    if with_complexity:
                        assert complexity_cfg is not None  # a stated complexity implies the config
                        # mu of the MASKED target (a <constant> prices one symbol unit): the
                        # only complexity a user can state at inference without knowing the
                        # constants. complexity() measures the canonical form, so the target
                        # dialect does not matter. Exact in float64 (mu < 2**53 with room to spare).
                        mu = int(simplipy_engine.complexity(list(skeleton)))
                        # The caller states the complexity, so it is compact and entirely harness-owned.
                        # The stated form: exact, (mean, spread) or a [lower, upper] range,
                        # mixed by complexity_block.forms (FlashANSRDataset fills it in for every config).
                        forms = complexity_cfg.get("forms") or (
                            {"spread": 1.0} if complexity_cfg.get("spread") is not None else {"exact": 1.0})
                        form_draw, form = float(rng.random()), None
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
                            # A mean and a spread: the caller states roughly
                            # where the complexity lies, sigma log-normal in complexity units, the stated
                            # mean mu + sigma * eps. sigma -> 0 is the exact statement.
                            spread_cfg = complexity_cfg["spread"]
                            complexity_sigma = float(spread_cfg["median"]) * math.exp(
                                float(spread_cfg["log_sd"]) * float(rng.standard_normal()))
                            complexity_stated = float(mu) + complexity_sigma * float(rng.standard_normal())
                            block_tokens = [COMPLEXITY_START_TOKEN, COMPACT_CONSTANT_TOKEN, COMPACT_CONSTANT_TOKEN,
                                            COMPLEXITY_END_TOKEN]
                            block_numeric = [float("nan"), complexity_stated, complexity_sigma, float("nan")]
                            block_masked = [True, True, True, True]
                            variant = "spread"
                        else:
                            # A range: the true complexity lies uniformly inside
                            # [lower, upper]; the half-width is log-normal like the spread. The lower bound is
                            # clipped at 0 (no complexity is negative), so "at most upper" is a range too.
                            bounds_cfg = complexity_cfg["bounds"]
                            half_width = float(bounds_cfg["median"]) * math.exp(
                                float(bounds_cfg["log_sd"]) * float(rng.standard_normal()))
                            complexity_low = float(mu) - 2.0 * half_width * float(rng.random())
                            complexity_high = complexity_low + 2.0 * half_width
                            complexity_low = max(complexity_low, 0.0)
                            block_tokens = [COMPLEXITY_START_TOKEN, COMPLEXITY_RANGE_TOKEN, COMPACT_CONSTANT_TOKEN,
                                            COMPACT_CONSTANT_TOKEN, COMPLEXITY_END_TOKEN]
                            block_numeric = [float("nan"), float("nan"), complexity_low, complexity_high,
                                             float("nan")]
                            block_masked = [True] * 5
                            variant = "bounds"
                        if len(block_tokens) <= budget:
                            budget -= len(block_tokens)
                            prefix_elements.append(("complexity", block_tokens, block_numeric, block_masked,
                                                    [TASK_SEGMENT_COMPLEXITY] * len(block_tokens)))
                            complexity_draw = {"mu": mu, "variant": variant}
                            if variant == "spread":
                                complexity_draw.update(stated=complexity_stated, sigma=complexity_sigma)
                            elif variant == "bounds":
                                complexity_draw.update(low=complexity_low, high=complexity_high)
                        else:
                            n_skipped_task_blocks += 1

                    if len(prefix_elements) > 1:
                        prefix_elements = [prefix_elements[int(k)]
                                           for k in rng.permutation(len(prefix_elements))]
                    # No block follows the expression; the recorded order keeps its "suffix" list for its readers.
                    block_order = {"prefix": [e[0] for e in prefix_elements], "suffix": []}

                    prefix_tokens = [t for e in prefix_elements for t in e[1]]
                    prefix_numeric = [v for e in prefix_elements for v in e[2]]
                    prefix_masked = [m for e in prefix_elements for m in e[3]]
                    prefix_segments = [g for e in prefix_elements for g in e[4]]

                    if prefix_tokens:
                        base_numeric = (body_numeric if body_numeric is not None
                                        else [float("nan")] * len(tokens_to_encode))
                        task_mask = [False, *prefix_masked, *[False] * len(tokens_to_encode), False]
                        task_segments = [0, *prefix_segments, *[0] * len(tokens_to_encode), 0]
                        tokens_to_encode = [*prefix_tokens, *tokens_to_encode]
                        body_numeric = [*prefix_numeric, *base_numeric]

                # Numeric channel aligned with the FINAL input_ids ([<bos>, ..., <eos>]): values
                # only at compact <float> positions; merged downstream by ensure_numeric_channel.
                input_num = None if body_numeric is None else [float("nan"), *body_numeric, float("nan")]

                body_ids = tokenizer.encode(tokens_to_encode, oov=tokenizer_oov)
                input_ids = [bos_token_id, *body_ids, eos_token_id]
                if len(input_ids) > max_seq_len:
                    if worker_config.overlong == "redraw" and fixed_share is None:
                        # The whole problem goes; the next draw takes its row. A fixed set's entries are all
                        # served, so an over-length entry there still stops the stream.
                        n_overlong_redrawn += 1
                        continue
                    raise ValueError(
                        f"a training sequence of {len(input_ids)} tokens exceeds max_seq_len {max_seq_len}; the "
                        f"integer-fraction format never truncates (raise decoder_max_seq_len): {tokens_to_encode!r}")
                for key, value in problem_value_counts.items():
                    value_counts[key] += value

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
                    # 0 = expression/other, 1 = complexity: the per-position channel the trainer splits
                    # the CE by (per-task wandb curves).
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

                data_attn_mask_batch[i, : x_support.shape[0]] = 1
                data_attn_mask_batch[i, x_support.shape[0]:] = 0

                input_ids_batch[i, :] = tokenizer["<pad>"]
                input_ids_batch[i, : len(input_ids)] = input_ids

                constants_batch.append(literals)
                metadata_batch.append(metadata)

                i += 1
            payload: dict[str, Any] = {"metadata": metadata_batch, "constants": constants_batch}
            if task_blocks_on:
                payload["n_skipped_task_blocks"] = n_skipped_task_blocks
            if units_cfg is not None:
                for status, count in units_counts.items():
                    payload[f"n_units_{status}"] = count
                payload["n_units_redraws"] = units_redraws
            if distractor_cfg is not None:
                payload.update(distractor_counts)
            if missing_cfg is not None:
                payload.update(missing_counts)
            # Structural numbers the format has no exact spelling for, written <constant> in THIS batch.
            payload["n_numerals_out_of_set"] = n_numerals_out_of_set
            if exact_format:
                payload.update(value_counts)
            # Problems redrawn because their sequence was longer than max_seq_len (overlong: redraw only).
            if worker_config.overlong == "redraw":
                payload["n_overlong_redrawn"] = n_overlong_redrawn
            # Instances whose tagged canonicalization folded a degenerate sub-expression to a non-finite spelling
            # while filling THIS batch.
            payload["n_dropped_nonfinite"] = n_dropped_nonfinite
            # Problems the source could not realize, skipped while filling THIS batch (placeholder_counter_keys).
            payload["placeholder_counts"] = placeholder_counts
            if fixed_share is not None:
                payload["indices"] = list(entries)
            payload["worker"] = worker_config.index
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
