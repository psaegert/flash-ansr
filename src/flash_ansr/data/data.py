"""The :class:`FlashANSRDataset` training-data wrapper.

Wraps a :class:`symbolic_data.ProblemSource` (backed by a catalog) so that on-the-fly sampled or
pre-generated symbolic-regression problems can be tokenized and collated into the
padded tensor batches consumed during training.
"""
import collections
import math
import os
import time
import warnings
import types
from typing import Any, Callable, Generator, Literal, Sequence

import numpy as np
import torch
from datasets import Dataset, disable_progress_bars, load_from_disk
from simplipy import SimpliPyEngine
from tqdm import tqdm

from flash_ansr.data.collate import BatchFormatter
from flash_ansr.data.serialization import (
    COMPLEXITY_RANGE_TOKEN,
    COMPLEXITY_TOKENS,
    COMPACT_CONSTANT_TOKEN,
    TAGGED_DELIMITER_TOKENS,
    TARGET_DIALECT_EXPLICIT_REMOVED,
    TARGET_DIALECT_TAGGED,
    tagged_target_tokens,
)
from flash_ansr.data.holdout_family import check_holdout_family
from flash_ansr.data.streaming import (
    DEFAULT_MAX_WORKER_DEATHS, NUMBER_VALUE_COUNTER_KEYS, OVERLONG_MODES, SharedMemoryWorkerPool)
from flash_ansr.data.distractors import DISTRACTOR_COUNTER_KEYS, validate_distractor_block
from flash_ansr.data.fixed_set import FIXED_SET_META_KEY, FixedSet
from flash_ansr.data.streaming import LENGTH_COUNTER_KEYS, LengthTest
from flash_ansr.data.missing_values import MISSING_COUNTER_KEYS, validate_missing_values
from flash_ansr.data.units import UNITS_COUNTER_KEYS, validate_units_block
from flash_ansr.utils import numerals
from flash_ansr.utils.numeric import NUMERIC_DTYPE
from symbolic_data import LampleChartonCatalog, ProblemSource
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.removed import NEVER_RELEASED, T8_ERA_PIN, is_off, refuse_changed, refuse_removed
from flash_ansr.utils.config_io import load_config, save_config
from flash_ansr.utils.cpus import available_cores
from flash_ansr.utils.paths import substitute_root_path
from flash_ansr.utils.metrics import (
    build_expression_callable,
    estimate_curvature_metric,
    estimate_fisher_metric,
)


def check_target_dialect(target_dialect: "str | None", *, where: str) -> str:
    """The target dialect a config or caller names: ``'tagged'`` (also for ``None``, the default); the removed
    ``'explicit'`` dialect is refused by name, any other value as unknown."""
    if target_dialect is None or target_dialect == TARGET_DIALECT_TAGGED:
        return TARGET_DIALECT_TAGGED
    if target_dialect == TARGET_DIALECT_EXPLICIT_REMOVED:
        raise ValueError(f"{where} sets target_dialect={target_dialect!r}, but the explicit target dialect was "
                         f"removed: targets are the engine's tagged canonical form; {T8_ERA_PIN}")
    raise ValueError(f"Unknown target_dialect {target_dialect!r}: the one target dialect is {TARGET_DIALECT_TAGGED!r}.")


def _validate_task_block(raw: "dict[str, Any] | None", *, name: str,
                         probability_keys: tuple[str, ...],
                         int_keys: tuple[str, ...] = ()) -> "dict[str, Any] | None":
    """Validate a v24 task-block config mapping: exact keys, probabilities in [0, 1].

    Priors are pinned explicitly, never defaulted -- a missing or unknown key is refused
    loudly, like the noise-mixture spec on the symbolic-data side."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a mapping, got {raw!r}")
    required = set(probability_keys) | set(int_keys)
    if set(raw) != required:
        raise ValueError(
            f"{name} must carry exactly {sorted(required)} (got {sorted(raw)}); "
            f"priors are pinned explicitly, never defaulted")
    validated: dict[str, Any] = {}
    for key in probability_keys:
        probability = float(raw[key])
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"{name}.{key} must be a probability in [0, 1], got {raw[key]!r}")
        validated[key] = probability
    for key in int_keys:
        value = int(raw[key])
        if value < 1:
            raise ValueError(f"{name}.{key} must be a positive integer, got {raw[key]!r}")
        validated[key] = value
    return validated


COMPLEXITY_FORMS = ("exact", "spread", "bounds")

#: Dataset options that were removed, refused by name when set (see :mod:`flash_ansr.removed`).
REMOVED_DATASET_KEYS: dict[str, str] = {
    "predict_y_block": "the <predict_y> block was removed; " + T8_ERA_PIN,
    "residual_block": "the <predict_residual> block was removed; " + T8_ERA_PIN,
    "mask_block": ("the mask modes and the <predict_constants> block were removed: in the one output format every "
                   "free parameter is a <constant>; " + T8_ERA_PIN),
    "noise_block": "the noise block was removed; " + NEVER_RELEASED,
    "preprocessor": "training-time prompt preprocessing was removed: flash-ansr 0.20.2 already refused it at the first batch. Prompts at inference are unaffected.",
}

#: Options that have one value now, each with that value: written with it, the key is ignored; any other value is
#: refused by name; absent, it means the value.
FIXED_DATASET_SETTINGS: dict[str, Any] = {
    # every input the encoder is not given is written as NaN
    "absent_inputs": "zero",
    # an unused input column is not shown (its values are NaN), apart from the distractors
    "padding": "zero",
}
#: Why an option of FIXED_DATASET_SETTINGS has one value, where that does not follow from the option alone.
FIXED_DATASET_WHY: dict[str, str] = {
    "padding": "random padding needed nan_bits absent inputs, and absent inputs are always zero",
}
#: Removed keys inside ``complexity_block``.
REMOVED_COMPLEXITY_KEYS: dict[str, str] = {
    "p_hypothesize": ("hypothesized complexity was removed; the stated complexity (p_present) stays; "
                      + T8_ERA_PIN),
}


def _validate_complexity_forms(raw: Any) -> dict[str, float]:
    """``complexity_block.forms``: the mixture over the three STATED forms -- ``exact`` (one value),
    ``spread`` (a mean and a spread) and ``bounds`` (a lower and an upper bound). Non-negative weights over a subset of
    the three, normalized here; at least one positive."""
    if not isinstance(raw, dict) or not raw or not set(raw) <= set(COMPLEXITY_FORMS):
        raise ValueError(f"complexity_block.forms must map a subset of {list(COMPLEXITY_FORMS)} to weights, got {raw!r}")
    out = {key: float(value) for key, value in raw.items()}
    if not all(math.isfinite(value) and value >= 0 for value in out.values()) or sum(out.values()) <= 0:
        raise ValueError(f"complexity_block.forms: weights must be finite, non-negative and not all zero, got {raw!r}")
    total = sum(out.values())
    return {key: value / total for key, value in out.items() if value > 0}


def _validate_complexity_spread(raw: Any) -> dict[str, float]:
    """``complexity_block.spread``: the log-normal prior of the stated spread sigma, in simplipy complexity units --
    exactly ``median`` and ``log_sd``, both positive (no bounds on sigma itself)."""
    if not isinstance(raw, dict) or set(raw) != {"median", "log_sd"}:
        raise ValueError(f"complexity_block.spread must carry exactly ['log_sd', 'median'], got {raw!r}")
    out = {key: float(raw[key]) for key in ("median", "log_sd")}
    if not all(math.isfinite(value) and value > 0 for value in out.values()):
        raise ValueError(f"complexity_block.spread: median and log_sd must be positive and finite, got {raw!r}")
    return out


class FlashANSRDataset:
    """Dataset wrapper for amortized neural symbolic regression training.

    Manages skeleton sampling, support point generation and collation into
    model-ready batches. Can also compile
    streaming output into an on-disk `datasets.Dataset` for deterministic
    iteration.

    Parameters
    ----------
    source : ProblemSource
        symbolic-data problem source streaming ready-to-use Problems (skeleton
        + support points) from its underlying generative catalog.
    tokenizer : Tokenizer
        Tokenizer used for expression serialization and padding.
    max_worker_deaths : int, default 10
        Worker processes the stream may lose within 1000 batches. A worker process that dies (killed by the system, a
        crash in native code) is logged with the draw it was on and replaced, and the stream goes on with another batch
        (a seeded stream or a fixed set with the same one); one more death than this stops the stream with an error. 0
        stops at the first.

    Notes
    -----
    This object owns a multiprocessing worker pool. Call `dataset.shutdown()`
    when done, or use it as a context manager
    (`with FlashANSRDataset(...) as dataset:`) so the pool is shut down
    automatically. If neither is done, a warning is emitted at garbage
    collection.
    """

    def __init__(
        self,
        source: ProblemSource,
        tokenizer: Tokenizer,
        unconditional_prob: float = 0.0,
        condition_dropout: float | None = None,
        target_dialect: "str | None" = TARGET_DIALECT_TAGGED,
        complexity_block: "dict[str, Any] | None" = None,
        units_block: "dict[str, Any] | None" = None,
        distractor_block: "dict[str, Any] | None" = None,
        error_bars: bool = False,
        missing_values: "dict[str, Any] | None" = None,
        fixed_set: FixedSet | None = None,
        overlong: str | None = None,
        max_worker_deaths: int | None = None,
        **removed: Any,
    ) -> None:
        refuse_removed(removed, REMOVED_DATASET_KEYS, where="FlashANSRDataset")
        refuse_changed(removed, FIXED_DATASET_SETTINGS, where="FlashANSRDataset", why=FIXED_DATASET_WHY)
        unknown = sorted(set(removed) - set(REMOVED_DATASET_KEYS) - set(FIXED_DATASET_SETTINGS))
        if unknown:
            raise TypeError(f"FlashANSRDataset got unexpected keyword arguments {unknown}")
        self.source = source
        self.tokenizer = tokenizer
        #: A fixed set (flash_ansr.data.fixed_set) this dataset serves instead of drawing from ``source``; ``source``
        #: still supplies the catalog's engine, variables and support bound.
        self.fixed_set = fixed_set
        # Fraction of generated examples emitted UNCONDITIONED (no condition) -> first-class optional
        # condition (CFG). 0.0 = every example conditioned (original behavior). A validation set at the
        # training rate reads both branches; the trainer splits its CE by branch (ce_split/val/.../data_cond,
        # .../data_uncond).
        #
        # `condition_dropout` is the v24 canonical name for the same probability (10% condition
        # dropout: the model has to learn to predict unconditionally). A dropped instance routes to
        # the model's learned null_memory (see streaming.draw_condition_mask). Both spellings
        # accepted; giving both with different values is an error.
        if condition_dropout is not None:
            condition_dropout = float(condition_dropout)
            if unconditional_prob and float(unconditional_prob) != condition_dropout:
                raise ValueError(
                    f"Conflicting condition_dropout={condition_dropout} and "
                    f"unconditional_prob={unconditional_prob}: give one (they name the same "
                    f"per-instance dropout probability)."
                )
            self.unconditional_prob = condition_dropout
        else:
            self.unconditional_prob = float(unconditional_prob)
        # Targets are written in the vocabulary's constants format (flash_ansr.utils.numerals): in the integer-fraction
        # format structural numbers ride integer tokens and every free parameter is <constant>; in the exact format
        # a free parameter SimpliPy keeps exact is written as its value too, a negative one with the grammar's neg.
        # <float> carries the numbers the CALLER supplies (a stated complexity). The format's tokens and <float>
        # are required.
        self.constants_format = tokenizer.constants_format or numerals.CONSTANTS_FORMAT
        required_tokens: tuple[str, ...] = (
            "<constant>", *numerals.FORMAT_TOKENS[self.constants_format], COMPACT_CONSTANT_TOKEN)
        if self.constants_format == numerals.EXACT_FORMAT:
            required_tokens = (*required_tokens, numerals.NEG_TOKEN)
        missing_tokens = [token for token in required_tokens if token not in tokenizer]
        if missing_tokens:
            raise ValueError(
                f"the {self.constants_format!r} constants format requires the tokens "
                f"{list(required_tokens)}, but the tokenizer is missing {missing_tokens}."
            )
        # Targets are the engine's TAGGED CANONICAL output (contract A3), the form the integer-fraction format's
        # fittable-slot walk is defined on; they need the tagged delimiter tokens.
        check_target_dialect(target_dialect, where="FlashANSRDataset")
        missing_delimiters = [token for token in TAGGED_DELIMITER_TOKENS if token not in tokenizer]
        if missing_delimiters:
            raise ValueError(
                f"tagged targets require the delimiter tokens {list(TAGGED_DELIMITER_TOKENS)}, but the tokenizer is "
                f"missing {missing_delimiters}."
            )
        # Every operator token the catalog's engine can put into a target must be in the vocabulary: every one the
        # tagged dialect does not write as a bag, plus the bags (serialization.tagged_target_tokens). Simplification can produce an operator the catalog never samples --
        # on SimpliPy 0.15, 1 in 300 test-catalog draws carried an atan2 nobody drew -- and an unknown target token
        # kills the data worker mid-stream, where it surfaced only as a missing 'metadata' key. Refused here instead,
        # by name.
        engine = getattr(getattr(source, "catalog", None), "simplipy_engine", None)
        if engine is not None:
            engine_tokens = tagged_target_tokens(engine.operator_arity)
            missing_engine_tokens = sorted(token for token in engine_tokens if token not in tokenizer)
            if missing_engine_tokens:
                raise ValueError(
                    f"The tokenizer has no token for {missing_engine_tokens}, which the catalog's engine can put into a "
                    "target (simplification may produce any engine operator, sampled or not). Add them to the "
                    "tokenizer's operators."
                )
            if self.constants_format == numerals.EXACT_FORMAT:
                # The exact format keeps a fittable number by SimpliPy's own decision; an engine without it is
                # refused here, not in a worker.
                numerals.check_number_form(engine)
        # The task block: the optional stated <complexity>, compact on the numeric channel, requiring the expression
        # wrappers and its block tokens up front.
        # An optional `spread` turns the stated complexity into a mean and a spread:
        # the block carries (mu + sigma * eps, sigma), sigma log-normal in complexity units, eps standard normal.
        # Optional `forms` and `bounds`: a stated complexity comes in one of three
        # forms -- exact, (mean, spread), or a [lower, upper] range drawn uniformly around the true value, its half-width
        # log-normal like the spread -- mixed by `forms`. Without `forms`, a config with `spread` states the spread form
        # and one without states the exact form, as before.
        extras: dict[str, Any] = {}
        if isinstance(complexity_block, dict):
            complexity_block = dict(complexity_block)
            refuse_removed(complexity_block, REMOVED_COMPLEXITY_KEYS, where="complexity_block")
            for key in REMOVED_COMPLEXITY_KEYS:     # written off (0.0), as older configs write it: ignored
                if key in complexity_block and is_off(complexity_block[key]):
                    complexity_block.pop(key)
            for key in ("spread", "bounds", "forms"):
                if key in complexity_block:
                    extras[key] = complexity_block.pop(key)
        self.complexity_block = _validate_task_block(
            complexity_block, name="complexity_block",
            probability_keys=("p_present",))
        if self.complexity_block is not None:
            for key in ("spread", "bounds"):
                if key in extras:
                    self.complexity_block[key] = _validate_complexity_spread(extras[key])
            if "forms" in extras:
                forms = _validate_complexity_forms(extras["forms"])
            else:
                forms = {"spread": 1.0} if "spread" in self.complexity_block else {"exact": 1.0}
            for form in ("spread", "bounds"):
                if form in forms and form not in self.complexity_block:
                    raise ValueError(f"complexity_block.forms states {form!r}: give complexity_block.{form} "
                                     f"(median, log_sd) as well")
            if "bounds" in forms and COMPLEXITY_RANGE_TOKEN not in tokenizer:
                raise ValueError(f"complexity_block.forms 'bounds' requires the {COMPLEXITY_RANGE_TOKEN} token "
                                 f"in the tokenizer")
            self.complexity_block["forms"] = forms
        # Units augmentation (flash_ansr.data.units): a change of units along
        # the law's own dimensional symmetry. The dimension inference reads the TAGGED canonical target.
        self.units_block = validate_units_block(units_block)
        # Distractors (flash_ansr.data.distractors): some unused input columns keep their drawn values.
        self.distractor_block = validate_distractor_block(distractor_block)
        # Error bars: emit each point's lower/upper bars ("err_tensors"), for a model built with
        # encoder_error_bars. The bars come from the source's structure x shape noise model (symbolic-data).
        self.error_bars = bool(error_bars)
        # Absent inputs (flash_ansr.data.missing_values): every input the encoder does not know -- an unused column,
        # an absent bar, a missing value -- is written as NaN, which the encoder reads as all-zero bits.
        self.missing_values = validate_missing_values(missing_values)
        # What a training sequence longer than the decoder's length does (streaming.OVERLONG_MODES).
        self.overlong = "raise" if overlong is None else str(overlong)
        if self.overlong not in OVERLONG_MODES:
            raise ValueError(f"overlong must be one of {list(OVERLONG_MODES)}, got {overlong!r}")
        # How many of its worker processes the stream may lose (streaming.WORKER_DEATH_WINDOW).
        if max_worker_deaths is None:
            max_worker_deaths = DEFAULT_MAX_WORKER_DEATHS
        if isinstance(max_worker_deaths, bool) or not isinstance(max_worker_deaths, int) or max_worker_deaths < 0:
            raise ValueError(f"max_worker_deaths must be a non-negative integer, got {max_worker_deaths!r}")
        self.max_worker_deaths = max_worker_deaths
        if self.complexity_block is not None:
            missing_wrappers = [t for t in ("<expression>", "</expression>") if t not in tokenizer]
            if missing_wrappers:
                raise ValueError(f"task blocks require the expression wrappers, missing {missing_wrappers}.")
        if self.complexity_block is not None:
            missing_tokens = [t for t in COMPLEXITY_TOKENS if t not in tokenizer]
            if missing_tokens:
                raise ValueError(f"complexity_block requires tokens {list(COMPLEXITY_TOKENS)}, missing {missing_tokens}.")
        if self.overlong == "redraw_formula":
            LengthTest.check(source.catalog)
        self.data = None
        #: Monotone worker-counter sums (skipped blocks, restructure gate, drops).
        self.stream_counters: dict[str, int] = {}
        #: The index of the stream worker that filled the batch ``iterate`` yielded last (diagnostics).
        self.last_batch_worker: int | None = None

        self._collator = BatchFormatter(tokenizer=tokenizer)
        self._stream = SharedMemoryWorkerPool(
            source=source,
            tokenizer=tokenizer,
            complexity_block=self.complexity_block,
            units_block=self.units_block,
            distractor_block=self.distractor_block,
            error_bars=self.error_bars,
            missing_values=self.missing_values,
            overlong=self.overlong,
            max_worker_deaths=self.max_worker_deaths,
        )

    def __del__(self) -> None:  # pragma: no cover - defensive cleanup
        # __init__ validates before it builds the stream, so a rejected config leaves the
        # instance without `_stream`; the destructor must not raise on top of that.
        stream = getattr(self, "_stream", None)
        if stream is not None and stream.is_initialized:
            warnings.warn(
                "FlashANSRDataset was not explicitly shut down. "
                "Call `dataset.shutdown()` for cleaner resource management. Shutting down in destructor.",
            )
            self.shutdown()

    def __enter__(self) -> "FlashANSRDataset":
        return self

    def __exit__(self, exc_type: type | None, exc: BaseException | None, exc_tb: types.TracebackType | None) -> None:  # pragma: no cover - convenience helper
        self.shutdown()

    @property
    def simplipy_engine(self) -> SimpliPyEngine:
        """The :class:`~simplipy.SimpliPyEngine` used by this dataset's underlying catalog."""
        return self.source.catalog.simplipy_engine

    @property
    def condition_dropout(self) -> float:
        """The per-instance condition-dropout probability (v24 name for ``unconditional_prob``)."""
        return self.unconditional_prob

    @classmethod
    def from_config(cls, config: dict[str, Any] | str) -> "FlashANSRDataset":
        """Instantiate from a YAML/dict config.

        Paths are normalized via `load_config` and `substitute_root_path`. The
        config carries a `source:` block: `{catalog: <path-to-catalog-yaml OR
        inline dict>, sampling: {...}}`. The catalog (a generative
        `lample_charton` catalog) is loaded into a dict and handed to a
        `ProblemSource`.

        Parameters
        ----------
        config : dict or str
            Dataset config or path to a YAML file.

        Returns
        -------
        FlashANSRDataset
            Dataset wrapper with its tokenizer wired.
        """
        config_ = load_config(config)

        if "dataset" in config_.keys():
            config_ = config_["dataset"]

        # Before anything is built: a removed option is refused by name, not after the catalog has loaded.
        refuse_removed(config_, REMOVED_DATASET_KEYS, where="dataset config")
        refuse_changed(config_, FIXED_DATASET_SETTINGS, where="dataset config", why=FIXED_DATASET_WHY)
        target_dialect = check_target_dialect(config_.get("target_dialect"), where="dataset config")
        for key in ("source", "tokenizer"):
            if key not in config_:
                raise ValueError(f"Dataset config is missing required key {key!r}.")

        source_cfg = config_["source"]
        if "catalog" not in source_cfg:
            raise ValueError("Dataset config `source` block is missing required key 'catalog'.")
        catalog_cfg = source_cfg["catalog"]

        if isinstance(config, str) and isinstance(catalog_cfg, str) and catalog_cfg.startswith('.'):
            catalog_cfg = os.path.join(os.path.dirname(config), catalog_cfg)  # pragma: no cover - config guard
        if isinstance(catalog_cfg, str):
            catalog_cfg = substitute_root_path(catalog_cfg)

        # `source.catalog` may be: a curated NAME[@version] (resolved from HF), a catalog config path,
        # an inline generative-catalog dict, or a DIRECTORY holding a saved generative catalog (a fixed
        # validation pool). ProblemSource resolves names / paths / inline configs via build_catalog; only
        # the saved-directory form is loaded into an instance first (build_catalog has no saved-dir loader).
        catalog_spec: Any
        if isinstance(catalog_cfg, str) and os.path.isdir(catalog_cfg):
            catalog_spec = LampleChartonCatalog.load(catalog_cfg)
        else:
            catalog_spec = catalog_cfg

        source_obj = ProblemSource({"catalog": catalog_spec, "sampling": source_cfg.get("sampling", {})})
        # The holdout family key the catalog config names must be the one symbolic-data built (an older
        # symbolic-data ignores the key and builds the legacy holdout); see flash_ansr.data.holdout_family.
        check_holdout_family(catalog_cfg, source_obj.catalog, where="dataset")

        # The catalog's `simplify` is symbolic-data's parameter, which flash-ansr only passes
        # through -- and symbolic-data still offers its own `simplify='sympy'` skeleton path.
        # flash-ansr removed SymPy simplification (2026-08-18: it is an ablation of
        # the product simplifier, and ablations do not live in production code), so the removal on
        # this side is a REFUSAL at the boundary: flash-ansr will not build a data source that
        # routes into it. Checked on the constructed catalog rather than the raw config so every
        # spelling is covered (inline dict, config path, curated name, saved directory).
        # Construction does not sample, so nothing has run through the removed path yet.
        catalog_simplify = getattr(source_obj.catalog, "simplify", None)
        if catalog_simplify is not None and not isinstance(catalog_simplify, bool):
            raise ValueError(
                f"The catalog config requests simplify={catalog_simplify!r}. flash-ansr removed the "
                "simplify='sympy' path (2026-08-18): SymPy simplification was an ablation of the "
                "product simplifier, and ablations do not live in production code. symbolic-data "
                "still implements it, but flash-ansr refuses to build a data source that routes into "
                "it. Set `simplify: true` (SimpliPy, the product default) or `simplify: false` in the "
                "catalog config. There is no fallback -- this config is refused rather than silently "
                "served by a different simplifier."
            )

        tokenizer = Tokenizer.from_config(config_["tokenizer"])

        # A fixed set: the file (relative to the config) and its sha256, checked against the file and against the
        # recipe the file was built from (flash_ansr.data.fixed_set).
        fixed_set = None
        if FIXED_SET_META_KEY in config_:
            block = config_[FIXED_SET_META_KEY]
            if not isinstance(block, dict) or set(block) != {"path", "sha256"}:
                raise ValueError(f"{FIXED_SET_META_KEY} takes exactly the keys 'path' and 'sha256', got {block!r}")
            path = substitute_root_path(str(block["path"]))
            if isinstance(config, str) and not os.path.isabs(path):
                path = os.path.join(os.path.dirname(substitute_root_path(config)), path)
            fixed_set = FixedSet.open(os.path.normpath(path), str(block["sha256"]), config_)

        return cls(
            source=source_obj,
            tokenizer=tokenizer,
            unconditional_prob=config_.get("unconditional_prob", 0.0),
            # v24 canonical key for the same probability; the constructor rejects a conflict.
            condition_dropout=config_.get("condition_dropout"),
            target_dialect=target_dialect,
            complexity_block=config_.get("complexity_block"),
            units_block=config_.get("units_block"),
            distractor_block=config_.get("distractor_block"),
            error_bars=bool(config_.get("error_bars", False)),
            missing_values=config_.get("missing_values"),
            fixed_set=fixed_set,
            overlong=config_.get("overlong"),
            max_worker_deaths=config_.get("max_worker_deaths"),
        )

    def save(
        self,
        directory: str,
        *args: Any,
        config: dict[str, Any] | str | None = None,
        reference: str = "relative",
        recursive: bool = True,
        **kwargs: Any,
    ) -> None:
        """Persist the compiled dataset and its config.

        Parameters
        ----------
        directory : str
            Target directory for `dataset/` artifacts and `dataset.yaml`.
        config : dict or str, optional
            Config to save alongside the dataset. When omitted a warning is
            raised and only the data is stored.
        reference : str, default "relative"
            How to normalize paths when writing the config.
        recursive : bool, default True
            Whether to recursively resolve nested configs.
        *args, **kwargs : Any
            Passed to `datasets.Dataset.save_to_disk`.
        """
        if self.data is None:
            raise ValueError("No dataset to save. Please generate or load a dataset first.")

        directory = substitute_root_path(directory)
        os.makedirs(directory, exist_ok=True)

        self.data.save_to_disk(os.path.join(directory, "dataset"), *args, **kwargs)

        if config is None:
            warnings.warn(
                "No config specified, saving the model without a config file. "
                "Loading the model will require manual configuration.",
            )
        else:
            save_config(
                load_config(config, resolve_paths=True),
                directory=directory,
                filename="dataset.yaml",
                reference=reference,
                recursive=recursive,
                resolve_paths=True,
            )

    @classmethod
    def load(cls, directory: str) -> tuple[dict[str, Any], "FlashANSRDataset"]:
        """Load a saved dataset and its config from disk.

        Parameters
        ----------
        directory : str
            Directory containing `dataset.yaml` and `dataset/`.

        Returns
        -------
        tuple
            `(resolved_config, dataset)` with the dataset ready for iteration.

        Notes
        -----
        Unlike `FlashANSR.load`, which returns the model object directly, this
        method returns a `(config, dataset)` tuple. Unpack the result, e.g.
        `config, dataset = FlashANSRDataset.load(directory)`.
        """
        config_path = os.path.join(directory, "dataset.yaml")
        resolved_directory = substitute_root_path(directory)

        dataset = cls.from_config(config_path)
        dataset.data = load_from_disk(os.path.join(resolved_directory, "dataset"))

        return load_config(config_path), dataset

    def token_bucket_length(self, batch: dict[str, Any]) -> int:
        """The target length :meth:`collate` pads this raw batch to (a power of two)."""
        return self._collator.token_bucket_length(batch)

    def collate(self, batch: dict[str, Any], device: str | torch.device | int = "cpu") -> dict[str, Any]:
        """Format a raw batch into tensors expected by the model.

        Parameters
        ----------
        batch : dict
            Raw batch containing support points, targets, and metadata.
        device : str or torch.device or int, default "cpu"
            Device to place returned tensors on.

        Returns
        -------
        dict
            Collated batch with padded tensors and ensured numeric channel.
        """
        return self._collator.collate(batch, device=device)

    def compile(
        self,
        size: int | None = None,
        steps: int | None = None,
        batch_size: int | None = None,
        n_support: int | None = None,
        verbose: bool = False,
    ) -> None:
        """Materialize a streaming iterator into an on-disk dataset.

        Parameters
        ----------
        size : int, optional
            Total number of samples to generate (used if `steps` is None).
        steps : int, optional
            Number of iteration steps (overrides `size` when provided).
        batch_size : int, optional
            Per-step generation batch size; defaults to 1.
        n_support : int, optional
            Number of support points per equation; falls back to pool defaults.
        verbose : bool, default False
            Enable progress reporting.
        """
        disable_progress_bars()
        if size is None and steps is None:
            size = self.source.size_hint()
            if size is None:
                raise ValueError(
                    "Cannot infer a dataset size from an unbounded ProblemSource. "
                    "Pass an explicit `size` or `steps` to `compile()`."
                )

        self.data = Dataset.from_list(
            list(
                self.iterate(
                    size=size,
                    steps=steps,
                    batch_size=batch_size,
                    n_support=n_support,
                    verbose=verbose,
                    persistent=True,  # clone tensors out of worker shared memory before shutdown frees it (avoids use-after-free)
                )
            )
        )

    def _compute_expression_metrics(self, batch: dict[str, Any], metrics: Sequence[str] | str) -> None:
        expressions = batch.get("expression")
        x_tensors = batch.get("x_tensors")
        data_attn_mask = batch.get("data_attn_mask")
        if not expressions or x_tensors is None:
            return

        if isinstance(metrics, str):
            if metrics.lower() == "all":
                metrics_set = {"fisher", "hessian"}
            else:
                metrics_set = {metrics.lower()}
        else:
            metrics_set = set(m.lower() for m in metrics)
        compute_fisher = "fisher" in metrics_set
        compute_hessian = "hessian" in metrics_set
        if not (compute_fisher or compute_hessian):
            return

        if data_attn_mask is None:
            data_attn_mask = torch.ones(
                x_tensors.shape[:2],
                device=x_tensors.device,
                dtype=torch.bool,
            )

        compiled_cache: dict[tuple[str, ...], Callable[[torch.Tensor], torch.Tensor] | None] = {}
        fisher_vals: list[float] = []
        hessian_vals: list[float] = []

        for idx, expression_tokens in enumerate(expressions):
            expr_key = tuple(str(token) for token in expression_tokens)
            compiled_fn = compiled_cache.get(expr_key)
            if compiled_fn is None:
                try:
                    compiled_fn = build_expression_callable(
                        self.source.catalog.simplipy_engine,
                        expression_tokens,
                        self.source.catalog.variables,
                    )
                except Exception:
                    compiled_fn = None
                compiled_cache[expr_key] = compiled_fn

            if compiled_fn is None:
                if compute_fisher:
                    fisher_vals.append(float("nan"))
                if compute_hessian:
                    hessian_vals.append(float("nan"))
                continue

            mask = data_attn_mask[idx]
            X = x_tensors[idx]
            X = X[mask] if mask is not None else X
            X = X.to(dtype=NUMERIC_DTYPE)

            try:
                if compute_fisher:
                    fisher = estimate_fisher_metric(compiled_fn, X)
                    fisher_vals.append(float(fisher.detach().cpu().item()))
                if compute_hessian:
                    curvature = estimate_curvature_metric(compiled_fn, X)
                    hessian_vals.append(float(curvature.detach().cpu().item()))
            except Exception:
                if compute_fisher:
                    fisher_vals.append(float("nan"))
                if compute_hessian:
                    hessian_vals.append(float("nan"))

        if compute_fisher:
            batch["fisher_metric"] = torch.tensor(fisher_vals, dtype=NUMERIC_DTYPE)
        if compute_hessian:
            batch["curvature_metric"] = torch.tensor(hessian_vals, dtype=NUMERIC_DTYPE)

    def _initialize_stream(
        self,
        *,
        prefetch_factor: int,
        batch_size: int,
        n_per_equation: int,
        max_seq_len: int,
        max_n_support: int | None,
        num_workers: int | None,
        tokenizer_oov: Literal["unk", "raise"],
        unconditional_prob: float = 0.0,
        seed: int | None = None,
        fixed_shares: "list[Any] | None" = None,
    ) -> None:
        self._stream.initialize(
            prefetch_factor=prefetch_factor,
            batch_size=batch_size,
            n_per_equation=n_per_equation,
            max_seq_len=max_seq_len,
            max_n_support=max_n_support,
            num_workers=num_workers,
            tokenizer_oov=tokenizer_oov,
            unconditional_prob=unconditional_prob,
            seed=seed,
            fixed_shares=fixed_shares,
        )

    def shutdown(self) -> None:
        """Release multiprocessing workers and shared buffers."""
        self._stream.shutdown()

    def iterate(
        self,
        size: int | None = None,
        steps: int | None = None,
        batch_size: int | None = None,
        n_support: int | None = None,
        max_seq_len: int = 512,
        max_n_support: int | None = None,
        n_per_equation: int = 1,
        include_metrics: Sequence[str] | str | None = None,
        tokenizer_oov: Literal["unk", "raise"] = "raise",
        num_workers: int | None = None,
        prefetch_factor: int = 2,
        persistent: bool = False,
        unconditional_prob: float | None = None,
        keep_alive: bool = False,
        tqdm_kwargs: dict[str, Any] | None = None,
        verbose: bool = False,
        seed: int | None = None,
        shard: tuple[int, int] = (0, 1),
    ) -> Generator[dict[str, Any], None, None]:
        """Stream batches of synthetic data, or serve one pass of a fixed set.

        Parameters
        ----------
        size : int, optional
            Total number of samples to generate (used if `steps` is None).
        steps : int, optional
            Number of generation steps; overrides `size` when set.
        batch_size : int, optional
            Samples per step; defaults to 1.
        n_support : int, optional
            Support points per equation; pool default when None.
        max_seq_len : int, default 512
            Maximum prefix length for generated expressions.
        max_n_support : int, optional
            Upper bound for support points; used for padding.
        n_per_equation : int, default 1
            Number of datasets to draw per skeleton before moving on.
        include_metrics : Sequence[str] or str or None, default None
            Metrics to compute for each sampled expression. Supported values: "fisher", "hessian".
        tokenizer_oov : {"unk", "raise"}, default "raise"
            How to handle tokens missing from the tokenizer.
        num_workers : int, optional
            Worker count for multiprocessing; defaults to CPU count when None.
        prefetch_factor : int, default 2
            Jobs per worker to pre-schedule.
        persistent : bool, default False
            Clone tensors to detach from shared memory buffers.
        keep_alive : bool, default False
            Leave the worker pool running after a fully drained stream so the next
            iterate with identical settings reuses it. The caller then owns the pool
            and must call `shutdown()`.
        tqdm_kwargs : dict, optional
            Additional arguments forwarded to tqdm progress bars.
        verbose : bool, default False
            Enable progress reporting.
        seed : int, optional
            A test hook: seed the workers' generators (worker ``i`` draws from ``(seed, i)``), so a stream with
            the same settings and worker count writes the same instances. With more than one worker the ORDER of
            the batches still depends on timing; one worker gives a reproducible stream. ``None`` (the default) gives
            every batch a seed of its own, fresh from the operating system; the batch is the first one of the
            one-worker stream with that seed. Training runs do not seed their stream, and no training config sets
            this.
        shard : (int, int), default (0, 1)
            A fixed set only: ``(rank, world_size)`` of a data-parallel run. Rank ``rank`` serves its workers' shares
            of the file (flash_ansr.data.fixed_set), so the ranks together serve every entry once.

        A fixed set yields exactly one pass: ``size`` is ``None`` or the file's size, ``steps`` is ``None``, and each
        batch carries ``index``, the file indices of its rows. The last batch of a worker's share can be short.

        Yields
        ------
        dict
            Model-ready batch with tensors and optional prompt metadata.
        """
        if batch_size is None:
            batch_size = 1

        tqdm_kwargs = dict(tqdm_kwargs) if tqdm_kwargs else {}

        if self.data is not None:
            if include_metrics:
                warnings.warn(
                    "Metric computation is only supported for streaming datasets; ignoring include_metrics.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            precompiled_kwargs = tqdm_kwargs.copy()
            precompiled_kwargs.setdefault("desc", "Iterating over pre-compiled dataset")
            precompiled_kwargs.setdefault("disable", not verbose)
            precompiled_kwargs.setdefault("smoothing", 0.0)
            yield from tqdm(self.data, **precompiled_kwargs)
            return

        if self.fixed_set is not None:
            yield from self._iterate_fixed(
                size=size, steps=steps, batch_size=batch_size, max_seq_len=max_seq_len, max_n_support=max_n_support,
                n_per_equation=n_per_equation, include_metrics=include_metrics, tokenizer_oov=tokenizer_oov,
                num_workers=num_workers, prefetch_factor=prefetch_factor, persistent=persistent,
                unconditional_prob=unconditional_prob, keep_alive=keep_alive, tqdm_kwargs=tqdm_kwargs,
                verbose=verbose, seed=seed, shard=shard)
            return
        if getattr(self.source, "mode", "generate") != "generate":
            # Every stream worker would enumerate a finite catalog from its first entry, so a pool of several
            # workers repeats entries, and one worker fails when the catalog runs out.
            raise ValueError(
                "this dataset reads a finite catalog, which streams only as a fixed set: build the file with "
                "scripts/build_val_file.py and serve it with a `fixed_set: {path, sha256}` block")
        if steps is None and size is None:
            raise ValueError("Either size or steps must be specified.")

        if steps is None:
            assert size is not None
            steps = (size + batch_size - 1) // batch_size

        effective_unconditional_prob = self.unconditional_prob if unconditional_prob is None else float(unconditional_prob)
        self._initialize_stream(
            prefetch_factor=prefetch_factor,
            batch_size=batch_size,
            n_per_equation=n_per_equation,
            max_seq_len=max_seq_len,
            max_n_support=max_n_support,
            num_workers=num_workers,
            tokenizer_oov=tokenizer_oov,
            unconditional_prob=effective_unconditional_prob,
            seed=seed,
        )

        if not self._stream.buffers:
            raise RuntimeError("Multiprocessing resources are not properly initialized.")

        pool_size = self._stream.pool_size
        drained = False

        progress_kwargs = tqdm_kwargs.copy()
        progress_kwargs.setdefault("total", steps)
        progress_kwargs.setdefault("desc", "Generating Batches")
        progress_kwargs.setdefault("disable", not verbose)
        progress_kwargs.setdefault("smoothing", 0.0)
        pbar = tqdm(**progress_kwargs)

        try:
            for _ in range(min(pool_size, steps)):
                slot_idx = self._stream.acquire_slot()
                self._stream.submit_job(slot_idx, n_support)

            for step_id in range(steps):
                completed_slot_idx, metadata_and_constants = self._stream.get_completed_slot()
                batch_dict = self._assemble_batch(completed_slot_idx, metadata_and_constants, include_metrics,
                                                  persistent)

                yield batch_dict

                pbar.update(1)

                self._stream.release_slot(completed_slot_idx)
                if step_id + pool_size < steps:
                    slot_to_refill = self._stream.acquire_slot()
                    self._stream.submit_job(slot_to_refill, n_support)
            drained = True
        finally:
            pbar.close()
            # Keeping the pool alive across calls saves the workers' catalog parse, which
            # dominates a short run. Only a fully drained stream is safe to reuse: an
            # abandoned generator leaves jobs in flight, so that case still shuts down.
            if not (keep_alive and drained):
                self.shutdown()

    def _iterate_fixed(self, *, size: int | None, steps: int | None, batch_size: int, max_seq_len: int,
                       max_n_support: int | None, n_per_equation: int, include_metrics: "Sequence[str] | str | None",
                       tokenizer_oov: Literal["unk", "raise"], num_workers: int | None, prefetch_factor: int,
                       persistent: bool, unconditional_prob: float | None, keep_alive: bool,
                       tqdm_kwargs: dict[str, Any], verbose: bool, seed: int | None,
                       shard: tuple[int, int]) -> Generator[dict[str, Any], None, None]:
        """One pass of the fixed set: this rank's workers each serve their share, in batches of ``batch_size``."""
        assert self.fixed_set is not None
        if steps is not None or (size is not None and size != self.fixed_set.size):
            raise ValueError(f"a fixed set is served whole, one pass of its {self.fixed_set.size} entries: pass "
                             f"size=None or size={self.fixed_set.size} and no steps (got size={size}, steps={steps})")
        if seed is not None:
            raise ValueError("a fixed set seeds its own per-example draws; iterate it without seed")
        if n_per_equation != 1:
            raise ValueError("a fixed set serves each entry once: n_per_equation must be 1")
        rank, world_size = shard
        if not 0 <= rank < world_size:
            raise ValueError(f"shard {shard} names no rank of the run")
        workers = available_cores() if num_workers is None else int(num_workers)
        shares = self.fixed_set.shares(rank, world_size, workers)
        self._initialize_stream(
            prefetch_factor=prefetch_factor, batch_size=batch_size, n_per_equation=1, max_seq_len=max_seq_len,
            max_n_support=max_n_support, num_workers=workers, tokenizer_oov=tokenizer_oov,
            unconditional_prob=self.unconditional_prob if unconditional_prob is None else float(unconditional_prob),
            fixed_shares=shares)
        # Each worker's jobs: its share in file order, cut into batches. A worker refills only its own jobs, so at
        # most `prefetch_factor` slots per worker are in flight and the pool's slots always suffice.
        jobs = [collections.deque(share.indices[k:k + batch_size] for k in range(0, len(share.indices), batch_size))
                for share in shares]
        total = sum(len(queue) for queue in jobs)
        progress_kwargs = dict(tqdm_kwargs or {})
        progress_kwargs.setdefault("total", total)
        progress_kwargs.setdefault("desc", "Fixed set")
        progress_kwargs.setdefault("disable", not verbose)
        pbar = tqdm(**progress_kwargs)
        drained = False
        try:
            for _ in range(prefetch_factor):
                for worker, queue in enumerate(jobs):
                    if queue:
                        self._stream.submit_share_job(self._stream.acquire_slot(), worker, queue.popleft())
            for _ in range(total):
                completed_slot_idx, payload = self._stream.get_completed_slot()
                batch_dict = self._assemble_batch(completed_slot_idx, payload, include_metrics, persistent,
                                                  n_rows=len(payload["metadata"]))
                batch_dict["index"] = torch.tensor(payload["indices"], dtype=torch.long)
                yield batch_dict
                pbar.update(1)
                self._stream.release_slot(completed_slot_idx)
                worker = int(payload["worker"])
                if jobs[worker]:
                    self._stream.submit_share_job(self._stream.acquire_slot(), worker, jobs[worker].popleft())
            drained = True
        finally:
            pbar.close()
            if not (keep_alive and drained):
                self.shutdown()

    def _assemble_batch(self, completed_slot_idx: int, metadata_and_constants: dict[str, Any],
                        include_metrics: "Sequence[str] | str | None", persistent: bool,
                        n_rows: int | None = None) -> dict[str, Any]:
        """The batch a worker wrote into slot ``completed_slot_idx``, with its counters added to ``stream_counters``.
        ``n_rows`` keeps the slot's first rows only (a fixed set's short batch); ``None`` keeps the whole slot."""
        def rows(buffer: np.ndarray) -> np.ndarray:
            return buffer if n_rows is None else buffer[:n_rows]

        metadata_batch = metadata_and_constants["metadata"]
        self.last_batch_worker = metadata_and_constants.get("worker")
        metadata_fields: dict[str, list[Any]] = {}
        if metadata_batch:
            for key in metadata_batch[0]:
                metadata_fields[key] = [entry[key] for entry in metadata_batch]

        # Worker health counters ("counted, never silent" -- audit 2026-08-24:
        # they were shipped in the payload and read by nobody). Monotone sums
        # over the run, logged by the trainer.
        for counter_key in ("n_skipped_task_blocks", *LENGTH_COUNTER_KEYS,
                            "n_dropped_nonfinite", "n_numerals_out_of_set",
                            *UNITS_COUNTER_KEYS, *DISTRACTOR_COUNTER_KEYS,
                            *MISSING_COUNTER_KEYS, *NUMBER_VALUE_COUNTER_KEYS, "n_overlong_redrawn",
                            "n_worker_deaths"):
            value = metadata_and_constants.get(counter_key)
            if value is not None:
                self.stream_counters[counter_key] = (
                    self.stream_counters.get(counter_key, 0) + int(value))
        # Skipped placeholders, every key in every batch (streaming.placeholder_counter_keys).
        for counter_key, value in metadata_and_constants.get("placeholder_counts", {}).items():
            self.stream_counters[counter_key] = self.stream_counters.get(counter_key, 0) + int(value)

        batch_dict = {
            "x_tensors": torch.from_numpy(rows(self._stream.buffers["x_tensors"][completed_slot_idx])),
            "y_tensors": torch.from_numpy(rows(self._stream.buffers["y_tensors"][completed_slot_idx])),
            "data_attn_mask": torch.from_numpy(rows(self._stream.buffers["data_attn_mask"][completed_slot_idx])).to(torch.bool),
            "input_ids": torch.from_numpy(rows(self._stream.buffers["input_ids"][completed_slot_idx])),
            "constants": [
                torch.from_numpy(c)
                for c in metadata_and_constants["constants"]
            ],
        }
        # clone(), NOT .to() or a bare view: the pool recycles the ring slot on refill, and dereferencing a
        # view after the next batch is a hard SIGSEGV, not an exception. Anything that outlives its batch
        # must COPY (outlier_mask's bool cast copies).
        if self._stream.error_bars:
            batch_dict["err_tensors"] = torch.from_numpy(
                rows(self._stream.buffers["err_tensors"][completed_slot_idx])).clone()
        # T0 contract (key present <=> feature on): the contamination labels are
        # emitted only when the source runs a noise mixture.
        if getattr(self._stream.source, "noise_spec", None) is not None:
            batch_dict["outlier_mask"] = torch.from_numpy(
                rows(self._stream.buffers["outlier_mask"][completed_slot_idx])).to(torch.bool)
        batch_dict.update(metadata_fields)

        self._collator.ensure_numeric_channel(batch_dict)

        if include_metrics:
            self._compute_expression_metrics(batch_dict, include_metrics)

        if persistent:
            cloned_batch: dict[str, Any] = {}
            for key, value in batch_dict.items():
                if isinstance(value, torch.Tensor):
                    cloned_batch[key] = value.clone()
                elif key == "constants" and isinstance(value, list):
                    cloned_batch[key] = [tensor.clone() for tensor in value]
                elif key == "constants":
                    cloned_batch[key] = value
                else:
                    cloned_batch[key] = value
            batch_dict = cloned_batch
        return batch_dict

    def _benchmark(self, n_samples: int, batch_size: int, verbose: bool = False) -> dict[str, Any]:
        iteration_times = []
        time_1 = time.time()
        for _ in self.iterate(
            size=n_samples,
            steps=None,
            batch_size=batch_size,
            n_support=None,
            verbose=verbose,
        ):
            iteration_times.append(time.time() - time_1)
            time_1 = time.time()

        iteration_times_array = np.array(iteration_times)

        return {
            "mean_iteration_time": iteration_times_array.mean(),
            "std_iteration_time": iteration_times_array.std(),
            "min_iteration_time": iteration_times_array.min(),
            "max_iteration_time": iteration_times_array.max(),
        }

    def __len__(self) -> int:
        if self.fixed_set is not None:
            return self.fixed_set.size
        if self.data is None:
            raise ValueError("No dataset to get the length of. Please generate or load a dataset first.")

        return len(self.data)
