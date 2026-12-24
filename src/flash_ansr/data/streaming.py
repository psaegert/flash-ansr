"""Shared-memory streaming of procedurally generated training samples."""

import atexit
import collections
import logging
import math
import multiprocessing as mp
import pickle
import queue
import secrets
import signal
import threading
import traceback
import warnings
from dataclasses import dataclass, field, replace
from multiprocessing import shared_memory
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from typing import Any, Callable, Iterator, Literal, Sequence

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
from flash_ansr.data.units import UNITS_STATUSES, absorbs_units, apply_units


logger = logging.getLogger(__name__)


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
#: ``n_overlong_redrawn``; ``redraw_formula`` does too, and before that has the catalog draw another formula, by its own
#: redraw rule and before any data are drawn, for one no choice of units makes fit (:class:`LengthTest`), counted in
#: :data:`LENGTH_COUNTER_KEYS`. A sequence is never truncated.
OVERLONG_MODES = ("raise", "redraw", "redraw_formula")

#: ``overlong: redraw_formula``'s per-batch counters of the formulas the catalog redrew: those the length test refused,
#: and those over the catalog's own limit on the stored form (``sample_strategy.max_length``), never encoded.
LENGTH_COUNTER_KEYS = ("n_overlong_formulas_redrawn", "n_overlong_stored_redrawn")

#: The most tokens SimpliPy reads: ``simplify`` refuses a longer input. A copy of the engine's own limit, which SimpliPy
#: does not expose to Python.
SIMPLIPY_MAX_TOKENS = 4096

#: A stream replaces a worker process that died, and stops once more than ``max_worker_deaths`` (this default) of them
#: died while it delivered its last ``WORKER_DEATH_WINDOW`` batches. The window is counted in batches, not in time: a
#: stream that delivers nothing always stops, and a long one that loses a worker now and then goes on.
DEFAULT_MAX_WORKER_DEATHS = 10
WORKER_DEATH_WINDOW = 1000

#: Seconds a worker that was told to end, or whose result pipe has closed, gets to end by itself before it is killed.
WORKER_EXIT_GRACE_S = 5.0

#: The exit code of a worker that got SIGTERM, which it takes for the order to end.
_TERMINATED = 128 + signal.SIGTERM


def write_target(engine: Any, problem: Any, mode: Any, known: "tuple[list[str], list[str]] | None" = None,
                 ) -> "tuple[list[str], list[str], list[str], list[float], list[Any]]":
    """The stream's target for one realized problem: its concrete expression, the tagged canonical form of it (in the
    catalog's target canon ``mode``), the positional skeleton of that form with its literal values, and each literal
    site's numeral. Raises ``NonFiniteExpressionError`` when the tagged form is not finite; the stream drops such a
    problem (and the fixed-set build drops it by name).

    The tagged canonical differs STRUCTURALLY from the prefix canonical (rational literal spellings, negative exponents
    absorbed into pow, negation distributed into <sub> sections); see symbolic_data.token_ops.tagged_canonical.
    np.pi and np.e stay symbolic tokens; every NUMERIC literal is extracted and spelled by its role.

    ``known`` is an expression with its tagged canonical form in ``mode``, taken instead of canonicalizing that
    expression again (:attr:`LengthTest.known`)."""
    expression = substitute_constants(list(problem.skeleton), values=list(problem.constants), inplace=False)
    if known is not None and known[0] == expression:
        target_expression = list(known[1])
    else:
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


class LengthTest:
    """Whether a catalog's fresh formula can fit the decoder: the catalog's ``length_test`` (symbolic-data's
    ``LampleChartonCatalog.too_long``) under ``overlong: redraw_formula``.

    The formula is written as the stream writes it: its tagged canonical form in the catalog's target canon, its
    numbers in the vocabulary's constants format, ``<bos>``, ``<eos>`` and the expression wrappers. A stated complexity
    does not count: the stream leaves the block out where it would not fit. With a units block, a number a change of
    units can re-value counts as one token, the shortest it can become (``<constant>``), since the units are drawn
    later. A refused formula is therefore over the length in every choice of units; one that is kept meets the
    stream's own test on the sequence as written.

    A formula longer than SimpliPy reads (:data:`SIMPLIPY_MAX_TOKENS`, stored or in the tagged dialect) has no training
    sequence at all: it is refused, and counted with the others. No shorter stored form is refused for its stored
    length: the tagged canonicalization is a second simplification, which can shorten a long formula by more than half.

    A formula whose tagged form is not finite is kept, for the stream to drop and count as such, and so is one with a
    placeholder, whose value is not drawn yet.
    """

    def __init__(self, catalog: Any, tokenizer: Tokenizer, max_seq_len: int, units: bool) -> None:
        self.check(catalog)
        self.engine = catalog.simplipy_engine
        self.mode = _tagged_canonical_mode(catalog)
        self.constants_format = tokenizer.constants_format or numerals.CONSTANTS_FORMAT
        self.n_frame = 2 + 2 * ("<expression>" in tokenizer and "</expression>" in tokenizer)
        self.max_seq_len = max_seq_len
        self.units = units
        #: The last formula tested and its tagged canonical form, for write_target.
        self.known: tuple[list[str], list[str]] | None = None

    @staticmethod
    def check(catalog: Any) -> None:
        """Refuse a catalog that takes no length test."""
        if not hasattr(catalog, "length_test"):
            raise ValueError("overlong: redraw_formula needs a generative catalog that takes a length test, which "
                             f"this one ({type(catalog).__name__}) does not: use another catalog or a newer "
                             "symbolic-data, or set overlong: redraw")

    def shortest_length(self, expression: Sequence[str]) -> int:
        """The tokens of the shortest training sequence that states ``expression``, without a stated complexity."""
        tokens = [str(token) for token in expression]
        target = tagged_canonical(self.engine, tokens, mode=self.mode)
        self.known = (tokens, target)
        skeleton, values = mask_literals_positional(self.engine, target, keep_specials=True)
        written = literal_numerals(self.engine, target, keep_specials=True)
        spelled = target_numerals(self.engine, target, written, values, self.constants_format, self.mode)
        if self.units:
            spelled = [None if absorbs_units(numeral, fittable) else spelling for numeral, fittable, spelling
                       in zip(written, fittable_slots(self.engine, target), spelled)]
        return self.written_length(skeleton, spelled)

    def written_length(self, skeleton: Sequence[str], spelled: Sequence[str | None]) -> int:
        """The tokens of the training sequence that writes ``skeleton`` with the numbers ``spelled``
        (:func:`target_numerals`), without a stated complexity."""
        return len(serialize_numeral_tokens(skeleton, spelled, self.constants_format)[0]) + self.n_frame

    def readable(self, skeleton: Sequence[str]) -> bool:
        """Whether SimpliPy can read ``skeleton``, as stored and in the tagged dialect."""
        return (len(skeleton) <= SIMPLIPY_MAX_TOKENS
                and len(self.engine.to_tagged([str(token) for token in skeleton])) <= SIMPLIPY_MAX_TOKENS)

    def __call__(self, skeleton: Sequence[str]) -> bool:
        if "<constant>" in skeleton:
            return True
        if not self.readable(skeleton):
            return False
        try:
            return self.shortest_length(skeleton) <= self.max_seq_len
        except NonFiniteExpressionError:
            return True


def units_holdout_check(catalog: Any) -> Callable[[list[str]], bool] | None:
    """The check of a target re-valued by a change of units against the catalog's holdout pools
    (:func:`~flash_ansr.data.units.apply_units`'s ``is_held_out``), or None for a catalog without pools."""
    if not hasattr(catalog, "is_held_out"):
        return None

    def held_out(tokens: list[str]) -> bool:
        return bool(catalog.is_held_out(list(catalog.simplipy_engine.to_prefix(list(tokens))), [],
                                        assume_canonical=False))
    return held_out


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
    #: ``(seed, worker index)`` for a reproducible stream. ``None``: every job brings the seed of its batch.
    seed: tuple[int, int] | None = None
    #: The worker's index in its pool, reported with each batch it fills (diagnostics).
    index: int = 0
    #: A fixed set's share (flash_ansr.data.fixed_set): the worker serves exactly these file entries, in the batches
    #: its jobs name, instead of drawing from the source.
    fixed_share: FixedShare | None = None
    #: Batches to draw and drop before the first job. A seeded stream's replacement worker starts at the beginning of
    #: its generator, so it drops the batches its predecessor delivered: the stream stays the one its seed names.
    replay: int = 0


@dataclass
class _Worker:
    """A worker process as the supervisor sees it. Both pipes are this worker's alone, and the main process keeps only
    its own ends open, so the worker's death ends them whatever it was doing."""
    index: int
    process: BaseProcess
    #: To the worker: the shared buffers' names and its configuration, then a job each time it asks for one.
    jobs: Connection
    #: From the worker: an empty message to ask for a job, once when it is up and then when it draws the last row of a
    #: batch, and one pickled payload per filled slot.
    results: Connection
    #: The jobs it has: the one it is on, and at a batch's end the next. A job is ``(slot, content)``, and the content
    #: is the batch's seed, a tuple of file entries (a fixed set), or ``None`` (a seeded stream).
    assigned: collections.deque[tuple[int, Any]] = field(default_factory=collections.deque)
    #: It has its configuration.
    configured: bool = False
    #: It asked for a job and has not got one.
    asking: bool = False
    #: Batches it has delivered.
    delivered: int = 0


@dataclass(frozen=True)
class _Death:
    """A worker that died: what is known of it, for the log and for the error that stops the stream."""
    #: Batches the pool had delivered when it died.
    after: int
    description: str


#: Workers are SPAWNed, not forked. A trainer has CUDA initialised in the parent by the
#: time it opens a stream, and forking a CUDA process is undefined -- the child inherits
#: driver state it never initialised. Spawn costs a fresh interpreter per worker, paid
#: once per pool; `iterate(keep_alive=True)` is what keeps that off the validation path.
#: Everything the worker needs is picklable and passed explicitly: shared memory is
#: attached by NAME, and the source config is rebuilt into its own ProblemSource.
_MP = mp.get_context("spawn")

#: Tells a pool's supervisor thread to end the workers and itself.
_STOP = b"stop"


def _fresh_seed() -> int:
    """128 random bits from the operating system. They depend on no generator of this process, so neither another rank
    nor a run that resumes this one gets them again."""
    return secrets.randbits(128)


class SharedMemoryWorkerPool:
    """Manage worker processes that stream samples into shared memory.

    Two rules keep a worker's death (killed by the system, a crash in native code) from damaging anything but its own
    batch, at whatever moment it comes:

    - The processes share the buffers and nothing else, no lock and no queue. Each worker has a job pipe and a result
      pipe of its own, and no two jobs name the same slot.
    - The main process knows what each worker is on, because a worker gets a job only when it asks for one: when it is
      up, and then as it draws the last row of a batch. A thread of the main process, the supervisor, waits on all
      result pipes at once, and a pipe that ends is a death. The supervisor then logs it, puts the worker's jobs back
      and starts a new worker with the same configuration, by ``spawn`` like every worker (``_MP``).

    In a stream without a seed, every job brings a fresh one, and its batch is a function of that seed alone: the first
    batch of the one-worker stream with it. A job that is put back gets another seed, so a draw that crashes its worker
    does not come again by itself. In a seeded stream worker ``i`` draws all its batches from one generator, and a new
    worker draws its predecessor's again.

    Only a process that a signal ended is replaced. An exception in a worker, or a worker that exits by itself, is an
    error of the code and stops the stream. The log of a death names the seed and the draw the worker was on, so that a
    crash in native code can be traced: the main process knows the seed, and the worker keeps its batch and row in the
    shared buffer ``places``, where they outlive it.

    A worker that is alive but stuck keeps its pipe open, so the pool waits for it.
    """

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
        max_worker_deaths: int = DEFAULT_MAX_WORKER_DEATHS,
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
        self.max_worker_deaths = max_worker_deaths

        self._shms: dict[str, shared_memory.SharedMemory] = {}
        self.buffers: dict[str, np.ndarray] = {}
        self._shm_configs: dict[str, dict[str, Any]] = {}
        self._worker_configs: list[WorkerConfig] = []
        self._free_slots: collections.deque[int] = collections.deque()
        #: The jobs each worker takes its next one from: one deque for all of them, or its own for a fixed set.
        self._pending: list[collections.deque[tuple[int, Any]]] = []
        #: Filled slots with their payloads, and last the error that ended the supervisor, if one did.
        self._completed: queue.SimpleQueue[tuple[int, dict[str, Any]] | BaseException] = queue.SimpleQueue()
        self._supervisor: threading.Thread | None = None
        #: The pipe that wakes the supervisor: an empty message for a new job, ``_STOP`` to end.
        self._wake_reader: Connection | None = None
        self._wake_writer: Connection | None = None
        #: The supervisor's records: the batches the pool has delivered, and the workers it has lost.
        self._delivered = 0
        self._deaths: list[_Death] = []
        self.num_workers = 0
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
        """Allocate shared buffers and spin up producer workers (worker ``i`` seeded ``(seed, i)`` when given; without
        ``seed`` every batch has a seed of its own).

        With ``fixed_shares`` (one per worker), worker ``i`` serves share ``i`` of a fixed set, by the jobs
        :meth:`submit_share_job` hands it."""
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
        if (seed is None and fixed_shares is None
                and (self.source.method != "procedural" or self.source.size_hint() is not None)):
            # The source ends: it enumerates a finite set of expressions, and a new one per batch would begin with the
            # same ones each time. Each worker goes through its set once, as in a stream with a seed.
            seed = _fresh_seed()

        self.num_workers = available_cores() if num_workers is None else num_workers
        if fixed_shares is not None and len(fixed_shares) != self.num_workers:
            raise ValueError(f"{len(fixed_shares)} fixed-set shares for {self.num_workers} workers")
        self.pool_size = self.num_workers * prefetch_factor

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
            "places": {
                # per worker, not per slot: the batch it is on, counted from the start of its generator, and the row it
                # draws; both from 1, and row 0 while it draws none
                "shape": (self.num_workers, 2),
                "dtype": np.int64,
            },
        }

        # Each worker rebuilds its OWN ProblemSource from this config (with its own rng)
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
        self._worker_configs = [
            replace(worker_config, index=index, seed=None if seed is None else (seed, index),
                    fixed_share=None if fixed_shares is None else fixed_shares[index])
            for index in range(self.num_workers)]

        try:
            for name, cfg in shm_configs.items():
                self._shms[name] = shared_memory.SharedMemory(
                    create=True,
                    size=int(np.prod(cfg["shape"]) * np.dtype(cfg["dtype"]).itemsize),
                )
                cfg["name"] = self._shms[name].name
            self._shm_configs = shm_configs
            self.buffers = {
                name: np.ndarray(cfg["shape"], dtype=cfg["dtype"], buffer=self._shms[name].buf)
                for name, cfg in shm_configs.items()
            }
            self._free_slots.extend(range(self.pool_size))
            shared: collections.deque[tuple[int, Any]] = collections.deque()
            self._pending = [shared if fixed_shares is None else collections.deque() for _ in range(self.num_workers)]
            self._delivered = 0
            self._deaths = []
            self._wake_reader, self._wake_writer = _MP.Pipe(duplex=False)
            self._supervisor = threading.Thread(target=self._supervise, args=(self._wake_reader,), daemon=True,
                                                name="data-worker-supervisor")
            # Before multiprocessing ends the workers at exit, which the supervisor would take for deaths.
            atexit.register(self.shutdown)
            self._supervisor.start()
        except BaseException:
            self.shutdown()
            raise

        self._is_initialized = True

    def _supervise(self, wake: Connection) -> None:
        """The supervisor thread. It starts the workers, hands out the jobs, takes the results, replaces the dead and
        ends the workers; nothing else touches them. An error in it (a worker's own, or too many deaths) is what
        :meth:`get_completed_slot` raises."""
        workers: list[_Worker] = []
        n_deaths_reported = 0
        try:
            for index in range(self.num_workers):
                workers.append(_start_worker(index))
            while True:
                ready = wait([wake, *(worker.results for worker in workers)])
                if wake in ready and wake.recv_bytes() == _STOP:
                    return
                answers: list[tuple[tuple[int, Any] | None, bytes]] = []
                for worker in [worker for worker in workers if worker.results in ready]:
                    try:
                        message = worker.results.recv_bytes()
                    except (EOFError, OSError):  # the pipe ended, between two messages or inside one
                        self._account_for_death(worker)
                        workers[worker.index] = _start_worker(worker.index)
                        continue
                    if message:
                        answers.append((worker.assigned.popleft() if worker.assigned else None, message))
                        worker.delivered += 1
                        self._delivered += 1
                        continue
                    worker.asking = True
                    if not worker.configured:
                        worker.configured = True
                        _send(worker, (self._shm_configs, self._worker_configs[worker.index]))
                for worker in workers:
                    if worker.asking and self._pending[worker.index]:
                        worker.asking = False
                        worker.assigned.append(self._pending[worker.index].popleft())
                        _send(worker, worker.assigned[-1])
                for job, message in answers:  # unpickled once the workers are busy again
                    payload = pickle.loads(message)
                    if job is None or "worker_error" in payload:  # it can fail before its first job
                        raise RuntimeError(
                            f"A data worker failed: {payload['worker_error']}\n{payload['worker_traceback']}")
                    # In every batch, zero included: data-parallel ranks add up their counters key by key.
                    payload["n_worker_deaths"] = len(self._deaths) - n_deaths_reported
                    n_deaths_reported = len(self._deaths)
                    self._completed.put((job[0], payload))
        except BaseException as error:  # noqa: BLE001 - raised in the consumer's thread
            self._completed.put(error)
        finally:
            for worker in workers:  # a worker holds nothing another process needs, so it can end where it stands
                worker.process.terminate()
            for worker in workers:
                _end_worker(worker)

    def _account_for_death(self, worker: _Worker) -> None:
        """Reap a dead worker, log it and put its jobs back, each with a new seed if it had one. Raises when the worker
        ended by itself, or when the stream has lost too many."""
        killed_here = _end_worker(worker)
        config = self._worker_configs[worker.index]
        place = self.buffers["places"][worker.index]
        description = _describe_death(worker, killed_here, config.seed, batch=int(place[0]), row=int(place[1]))
        place[:] = 0  # for the next worker
        exitcode = worker.process.exitcode
        if exitcode is not None and exitcode >= 0 and exitcode != _TERMINATED:
            # The system and a crash end a process by a signal. This one ended itself, with nothing sent: an error
            # outside the worker's function (an import that fails), or a call of exit in a library.
            raise RuntimeError("A data worker ended by itself, not by a signal; its error output says more.\n"
                               f"- {description}")
        self._deaths.append(_Death(self._delivered, description))
        recent = [death for death in self._deaths if self._delivered - death.after < WORKER_DEATH_WINDOW]
        stops = len(recent) > self.max_worker_deaths
        logger.warning("Data %s. Deaths in this stream so far: %d. %s", self._deaths[-1].description, len(self._deaths),
                       "The stream stops." if stops else "A new worker takes over.")
        if stops:
            raise RuntimeError(
                f"The data stream stops: {len(recent)} of its worker processes died within {WORKER_DEATH_WINDOW} "
                f"batches, and max_worker_deaths is {self.max_worker_deaths}.\n"
                + "\n".join(f"- {death.description}" for death in recent))
        jobs = [(slot, _fresh_seed() if isinstance(content, int) else content) for slot, content in worker.assigned]
        self._pending[worker.index].extendleft(reversed(jobs))
        if config.seed is not None:
            config.replay += worker.delivered

    def shutdown(self) -> None:
        """End the workers and release the shared memory, whatever state either is in. Does nothing when nothing is
        open: a stream that is still open when the interpreter ends is shut down at exit, and its generator calls this
        again when the modules are already gone."""
        if self._init_signature is None:
            return
        try:
            if self._supervisor is not None and self._wake_writer is not None:
                self._wake_writer.send_bytes(_STOP)
                # It ends the workers, so none is left to attach to a buffer. When a garbage collection in the
                # supervisor itself finds the dataset, the supervisor ends them after this call.
                if self._supervisor is not threading.current_thread():
                    self._supervisor.join()
        finally:
            for shm in self._shms.values():
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
                shm.close()
            atexit.unregister(self.shutdown)
            self._is_initialized = False
            self._init_signature = None
            self._shms = {}
            self._shm_configs = {}
            self.buffers = {}
            self._worker_configs = []
            self._free_slots.clear()
            self._pending = []
            self._completed = queue.SimpleQueue()
            self._supervisor = None
            for wake in (self._wake_reader, self._wake_writer):
                if wake is not None:
                    wake.close()
            self._wake_reader = self._wake_writer = None
            self.num_workers = 0
            self.pool_size = 0

    def acquire_slot(self) -> int:
        """Reserve a buffer slot for a forthcoming job."""
        if not self._free_slots:
            raise RuntimeError("Every buffer slot is in use: release one before acquiring another.")
        return self._free_slots.popleft()

    def submit_job(self, slot_idx: int, n_support: int | None) -> None:
        """Queue a batch for a specific slot; the next worker without a job takes it. In a stream without a seed the
        batch gets its own here. ``n_support`` is ignored: the source config (``n_support: prior``) governs the support
        size of each sample."""
        unseeded = all(config.seed is None for config in self._worker_configs)
        self._submit(0, (slot_idx, _fresh_seed() if unseeded else None))

    def submit_share_job(self, slot_idx: int, worker: int, indices: Sequence[int]) -> None:
        """Queue a fixed-set job: worker ``worker`` fills slot ``slot_idx`` with exactly the file entries ``indices``
        of its share, in that order."""
        self._submit(worker, (slot_idx, tuple(int(i) for i in indices)))

    def _submit(self, worker: int, job: tuple[int, Any]) -> None:
        if self._wake_writer is None:
            raise RuntimeError("Multiprocessing resources are not properly initialized.")
        self._pending[worker].append(job)
        self._wake_writer.send_bytes(b"")

    def get_completed_slot(self) -> "tuple[int, dict[str, Any]]":
        """Block until a filled slot is available; returns (slot_idx, metadata payload).

        Raises the message of a worker that failed with an exception, and the error of a stream that lost too many
        workers (``max_worker_deaths``).

        The payload travels through the worker's result pipe itself instead of a SyncManager list proxy: every proxy
        access was a synchronous round-trip through the single-threaded manager process, pickling the full
        128-instance payload -- one global serialization point shared by all workers AND the consumer, measured to cap
        the whole pool at ~2.4 batches/s regardless of worker count (2026-08-31).
        """
        if self._supervisor is None:
            raise RuntimeError("Multiprocessing resources are not properly initialized.")
        completed = self._completed.get()
        if isinstance(completed, BaseException):
            self._completed.put(completed)  # the supervisor has ended: every later call raises it too
            raise completed
        return completed

    def release_slot(self, slot_idx: int) -> None:
        """Return a slot to the available pool after consumption."""
        self._free_slots.append(slot_idx)


def _start_worker(index: int) -> _Worker:
    """Start a process for worker ``index``. It gets its configuration once it is up, so a large one never waits in the
    pipe for a process that is still starting (or has died)."""
    jobs_reader, jobs_writer = _MP.Pipe(duplex=False)
    results_reader, results_writer = _MP.Pipe(duplex=False)
    process = _MP.Process(target=_producer_worker, args=(jobs_reader, results_writer), daemon=True)
    process.start()
    # From here on only the worker holds its two ends, so they close when it dies.
    jobs_reader.close()
    results_writer.close()
    return _Worker(index=index, process=process, jobs=jobs_writer, results=results_reader)


def _send(worker: _Worker, message: Any) -> None:
    try:
        worker.jobs.send(message)
    except BrokenPipeError:
        pass  # The worker is dead. Its result pipe has ended too, and that is where the supervisor handles a death.


def _end_worker(worker: _Worker) -> bool:
    """Wait for a worker that is ending and close the pipes to it. One that does not end is killed; returns whether it
    was."""
    ended = bool(wait([worker.process.sentinel], timeout=WORKER_EXIT_GRACE_S))
    if not ended:
        worker.process.kill()
    worker.process.join()
    worker.jobs.close()
    worker.results.close()
    return not ended


def _describe_death(worker: _Worker, killed_here: bool, seed: tuple[int, int] | None, batch: int, row: int) -> str:
    """Which worker died, of what, and what it was doing: the ``batch`` and ``row`` it was on (the buffer ``places``),
    with the seed or the file entry that makes the draw again. The seed is the batch's own, or ``seed``, the worker's in
    a seeded stream. ``Process.exitcode`` is negative for a signal."""
    exitcode = worker.process.exitcode
    if killed_here:
        cause = f"its result pipe closed, and it was killed when it had not ended {WORKER_EXIT_GRACE_S:g} s later"
    elif exitcode == _TERMINATED:
        cause = "SIGTERM"
    elif exitcode is None:  # another thread has just reaped the process and not yet noted its exit code
        cause = "exit code unknown"
    elif exitcode >= 0:
        cause = f"exit code {exitcode}"
    elif -exitcode == signal.SIGKILL:
        cause = "SIGKILL, killed from outside, possibly out of memory"
    else:
        known = {int(member): member.name for member in signal.Signals}
        cause = known.get(-exitcode, f"signal {-exitcode}")
    slot, content = worker.assigned[0] if worker.assigned else (None, None)
    if slot is None:
        job = "had no job"
    elif isinstance(content, tuple):
        job = f"was filling slot {slot} with the file entries {list(content)}"
    elif content is not None:
        job = f"was filling slot {slot} with the batch of seed {content}"
    else:
        job = f"was filling slot {slot}"
    batches = "1 batch" if worker.delivered == 1 else f"{worker.delivered} batches"
    if row == 0:
        place = "It was not drawing"
    elif isinstance(content, tuple):
        place = f"It was on row {row}, the file entry {content[row - 1]}"
    elif seed is None:
        place = f"It was drawing row {row}"
    else:
        stream = "the one-worker stream" if seed[1] == 0 else f"worker {seed[1]} in the stream"
        place = f"It was drawing row {row} of batch {batch} of {stream} with seed {seed[0]}"
    return (f"worker {worker.index} (pid {worker.process.pid}) died: {cause}. It had delivered {batches} and {job}. "
            f"{place}")


def _worker_jobs(jobs: Connection, replay: int) -> Iterator[tuple[tuple[int, Any], bool]]:
    """``(job, deliver)`` for each job the main process sends, until it closes the pipe. The first job comes ``replay``
    extra times before it counts, with ``deliver`` False: the worker draws those batches and drops them."""
    while True:
        _end_if_told()
        try:
            job = jobs.recv()
        except EOFError:
            return
        for _ in range(replay):
            yield job, False
        replay = 0
        yield job, True


class _Terminated(SystemExit):
    """A worker got SIGTERM. Any other ``SystemExit`` in it is an error."""


#: Whether this process is a worker that got SIGTERM.
_told_to_end = False


def _terminate(*_: Any) -> None:
    global _told_to_end
    _told_to_end = True
    raise _Terminated(_TERMINATED)


def _end_if_told() -> None:
    """End a worker that got SIGTERM and is still running. Compiled code can drop the exception of a signal handler that
    ran inside it: numpy's ``Generator.choice`` does when it chooses one entry from a list or an array of strings."""
    if _told_to_end:
        raise _Terminated(_TERMINATED)


def _producer_worker(jobs: Connection, results: Connection) -> None:
    """A worker process: reads its configuration and then its jobs from ``jobs``, one at a time, and answers each with
    the filled slot's payload in ``results``. An exception anywhere in it is sent as well, and stops the stream with
    its message. A panic in Rust code arrives as a ``BaseException`` that is no ``Exception``."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # An orderly exit: the libraries a worker imports hold named semaphores, which a killed process leaves behind.
    signal.signal(signal.SIGTERM, _terminate)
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
    try:
        results.send_bytes(b"")  # up: asks for the configuration and the first job
        shm_configs, worker_config = jobs.recv()
        _fill_slots(jobs, results, shm_configs, worker_config)
    except _Terminated:
        raise
    except BaseException as exc:  # noqa: BLE001 - reported to the main process, then raised
        results.send_bytes(pickle.dumps({
            "worker_error": f"{type(exc).__name__}: {exc}",
            "worker_traceback": traceback.format_exc(),
        }))
        raise


def _fill_slots(jobs: Connection, results: Connection, shm_configs: dict[str, dict[str, Any]],
                worker_config: WorkerConfig) -> None:
    """The worker's loop: draws problems and writes one batch per job into the slot the job names."""
    # In a seeded stream, the generator of all this worker's batches, seeded (seed, i) for worker i. Without a seed,
    # every job brings its batch's own.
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
    holdout_family_mismatch = holdout_family_error(worker_config.source_config.get("catalog"), catalog,
                                                   where="streaming worker")
    if holdout_family_mismatch is not None:
        raise holdout_family_mismatch
    simplipy_engine = catalog.simplipy_engine
    variables = catalog.variables
    # A fixed set: this worker's share of the file.
    fixed_share = worker_config.fixed_share
    fixed_problems: dict[int, Any] = {} if fixed_share is None else load_share(fixed_share)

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
    held_out_fn = units_holdout_check(catalog)
    noise_spec = getattr(source, "noise_spec", None)
    # overlong: redraw_formula: the catalog draws another formula for one that cannot fit.
    length_test: LengthTest | None = None
    if worker_config.overlong == "redraw_formula":
        from symbolic_data.generative import LONG_FOR_TEST, LONG_STORED   # LengthTest.check names a release without them
        length_test = LengthTest(catalog, tokenizer, max_seq_len, units=units_cfg is not None)
        catalog.length_test = length_test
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

    def problems_of(source: ProblemSource) -> Iterator[Any]:
        """The source yields ready Problems (handling skeleton sampling + support sampling internally, with the
        per-sample support size drawn from the catalog's prior). Consecutive problems share a skeleton when
        problems_per_expression > 1."""
        # The structure x shape noise model asks which columns an instance will show BEFORE it draws the noise, so that
        # errors in x and the y noise's `input` structure fall on visible columns only, used and distractor alike
        # (exchangeable: noise must not tell the two apart). The distractor choice is made there, once.
        if getattr(noise_spec, "structure", None) is not None and hasattr(source, "observed_columns"):
            source.observed_columns = ObservedColumns(distractor_cfg)
        return iter(source)

    problem_iter = problems_of(source)

    place = pools["places"][worker_config.index]

    try:
        # A job's content: the file entries to serve (a fixed set), the seed of the batch, or None (a seeded stream).
        for (slot_idx, content), deliver in _worker_jobs(jobs, worker_config.replay):
            place[0] += 1
            entries: tuple[int, ...] = tuple(content) if fixed_share is not None else ()
            if isinstance(content, int):
                # A new generator AND a new source on the same catalog: the source holds the rest of an expression's
                # problems, and the catalog's prior draws are made in blocks that it keeps as long as the generator
                # is the same object. With both new, nothing of an earlier batch is left.
                worker_rng = np.random.default_rng([content, 0])
                problem_iter = problems_of(
                    ProblemSource({**worker_config.source_config, "catalog": catalog}, rng=worker_rng))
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
            length_redrawn_before = None if length_test is None else dict(catalog.length_redrawn)
            n_skipped_task_blocks = 0
            units_counts = {status: 0 for status in UNITS_STATUSES}
            units_redraws = 0
            distractor_counts = {"n_distractor_instances": 0, "n_distractor_columns": 0,
                                 "n_distractor_scale_fallbacks": 0}
            missing_counts = {"n_missing_instances": 0, "n_missing_values": 0}
            placeholder_counts = dict.fromkeys(placeholder_keys, 0)

            asked = not deliver
            i = 0
            while i < n_rows:
                _end_if_told()
                place[1] = i + 1
                if i == n_rows - 1 and not asked:
                    # Ask for the next job now: it arrives while the last row is drawn, and the worker never waits.
                    results.send_bytes(b"")
                    asked = True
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
                        simplipy_engine, problem, tagged_canon_mode,
                        known=None if length_test is None else length_test.known)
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
                    if worker_config.overlong != "raise" and fixed_share is None:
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
            place[1] = 0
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
            # Problems redrawn because their sequence was longer than max_seq_len (not under overlong: raise).
            if worker_config.overlong != "raise":
                payload["n_overlong_redrawn"] = n_overlong_redrawn
            # Formulas the catalog redrew for their length while filling THIS batch.
            if length_redrawn_before is not None:
                for key, cause in zip(LENGTH_COUNTER_KEYS, (LONG_FOR_TEST, LONG_STORED)):
                    payload[key] = catalog.length_redrawn[cause] - length_redrawn_before.get(cause, 0)
            # Instances whose tagged canonicalization folded a degenerate sub-expression to a non-finite spelling
            # while filling THIS batch.
            payload["n_dropped_nonfinite"] = n_dropped_nonfinite
            # Problems the source could not realize, skipped while filling THIS batch (placeholder_counter_keys).
            payload["placeholder_counts"] = placeholder_counts
            if fixed_share is not None:
                payload["indices"] = list(entries)
            payload["worker"] = worker_config.index
            if deliver:
                results.send_bytes(pickle.dumps(payload))
    finally:
        for shm in shms.values():
            shm.close()
