"""The estimator's policy, in three config objects (plus the generation config in
:mod:`flash_ansr.utils.generation` and the :class:`~flash_ansr.scoring.RankingConfig`).

The rule: the constructor describes the ESTIMATOR, a call to ``fit``
describes the PROBLEM and the QUESTION. Anything that would stay the same across a thousand
problems is policy and lives here; anything that changes with the data at hand is an argument of
``fit``. Each object validates at construction so a typo cannot lie dormant, and each accepts a
plain mapping (``RefineConfig.from_mapping``) so a YAML config can spell it.
"""
from __future__ import annotations

import copy
import numbers
from dataclasses import dataclass, field, fields
from typing import Any, Literal, Mapping

from flash_ansr.refine import (RefineScope, TypedSpanPolicy, DEFAULT_REFINE_SCOPE, DEFAULT_TYPED_SPAN_POLICY,
                               TYPED_SPAN_POLICIES, ValueSpanPolicy, DEFAULT_VALUE_SPAN_POLICY, VALUE_SPAN_POLICIES,
                               ERROR_WEIGHTS, ErrorWeights)
from flash_ansr.scoring import RankingConfig, resolve_ranking
from flash_ansr.spelling import ConstantLadderConfig
from flash_ansr.utils.cpus import available_cores

RefinerMethod = Literal['curve_fit_lm', 'minimize_bfgs', 'minimize_lbfgsb', 'minimize_neldermead',
                        'minimize_powell', 'least_squares_trf', 'least_squares_dogbox']
REFINER_METHODS = ('curve_fit_lm', 'minimize_bfgs', 'minimize_lbfgsb', 'minimize_neldermead',
                   'minimize_powell', 'least_squares_trf', 'least_squares_dogbox')
P0_NOISES = ('uniform', 'normal', 'cauchy', 'magspan')
NUMPY_ERROR_POLICIES = ('ignore', 'warn', 'raise', 'call', 'print', 'log')


@dataclass(frozen=True)
class RefineConfig:
    """How a generated candidate's constants are fitted, re-spelled and pruned.

    ``method`` / ``n_restarts`` / ``p0_noise`` / ``p0_noise_kwargs`` drive the optimizer;
    ``scope`` says which literals of a candidate the refiner may move (``'fittable'``: the model
    predicts the typed literals -- exponents, root indices -- and the refiner fits the rest);
    ``typed_spans`` what happens to a PREDICTED literal in a typed position; ``value_spans`` what happens to a value
    the model WROTE at a fittable site (``'freeze_then_free'``: placeholders first, then the values freed once from
    where they were written; :data:`flash_ansr.refine.ValueSpanPolicy`); ``constant_ladder``
    the post-fit re-spelling (``True`` = defaults, ``False``/``None`` = off, a mapping overrides);
    ``prune_constant_budget`` how many top candidates (count, or a fraction in (0, 1]) get
    constant-pruning variants; ``numpy_errors`` the floating-point error policy in force during
    refinement; ``error_weights`` whether error bars of y (``fit(y_err=)``) weight the constant fit and
    the ranking: ``'auto'`` (default) weights whenever bars are given (chi2 fit, weighted FVU in the
    ranking, ``chi2`` / ``ndf`` on every candidate; see :meth:`FlashANSR.fit`), ``'off'`` fits and ranks
    unweighted, so the bars reach the encoder only.
    """

    method: RefinerMethod = 'curve_fit_lm'
    n_restarts: int = 8
    p0_noise: Literal['uniform', 'normal', 'cauchy', 'magspan'] | None = 'normal'
    p0_noise_kwargs: Mapping[str, Any] | None = field(default_factory=lambda: {'loc': 0.0, 'scale': 5.0})
    scope: RefineScope = DEFAULT_REFINE_SCOPE
    typed_spans: TypedSpanPolicy = DEFAULT_TYPED_SPAN_POLICY
    value_spans: ValueSpanPolicy = DEFAULT_VALUE_SPAN_POLICY
    constant_ladder: Mapping[str, Any] | bool | None = True
    prune_constant_budget: float = 0.0
    numpy_errors: Literal['ignore', 'warn', 'raise', 'call', 'print', 'log'] | None = 'ignore'
    error_weights: ErrorWeights = 'auto'

    def __post_init__(self) -> None:
        if self.method not in REFINER_METHODS:
            raise ValueError(f"RefineConfig.method must be one of {REFINER_METHODS}; got {self.method!r}")
        if not isinstance(self.n_restarts, numbers.Integral) or int(self.n_restarts) < 1:
            raise ValueError(f"RefineConfig.n_restarts must be a positive integer; got {self.n_restarts!r}")
        if self.p0_noise is not None and self.p0_noise not in P0_NOISES:
            raise ValueError(f"RefineConfig.p0_noise must be one of {P0_NOISES} or None; got {self.p0_noise!r}")
        if self.scope not in ('placeholders', 'fittable', 'all'):
            raise ValueError(f"RefineConfig.scope must be 'placeholders', 'fittable' or 'all'; got {self.scope!r}")
        if self.typed_spans not in TYPED_SPAN_POLICIES:
            raise ValueError(f"RefineConfig.typed_spans must be one of {TYPED_SPAN_POLICIES}; got {self.typed_spans!r}")
        if self.value_spans not in VALUE_SPAN_POLICIES:
            raise ValueError(f"RefineConfig.value_spans must be one of {VALUE_SPAN_POLICIES}; got {self.value_spans!r}")
        if self.value_spans == 'freeze_then_free' and self.scope != 'fittable':
            # 'placeholders' never frees a written value and 'all' frees typed literals with them: the cascade's two
            # rounds are defined against 'fittable' only
            raise ValueError("RefineConfig.value_spans='freeze_then_free' needs scope='fittable'; "
                             f"got scope={self.scope!r}")
        if self.numpy_errors is not None and self.numpy_errors not in NUMPY_ERROR_POLICIES:
            raise ValueError(f"RefineConfig.numpy_errors must be one of {NUMPY_ERROR_POLICIES} or None; got {self.numpy_errors!r}")
        if self.error_weights not in ERROR_WEIGHTS:
            raise ValueError(f"RefineConfig.error_weights must be one of {ERROR_WEIGHTS}; got {self.error_weights!r}")
        budget = float(self.prune_constant_budget)
        if budget < 0.0:
            raise ValueError(f"RefineConfig.prune_constant_budget must be >= 0; got {self.prune_constant_budget!r}")
        object.__setattr__(self, 'prune_constant_budget', budget)
        object.__setattr__(self, 'n_restarts', int(self.n_restarts))
        # `scope='all'` frees EVERY literal, typed ones included, so it already does what 'refine'
        # asks and leaves nothing for a freeze to keep or a duplicate to thaw. Coerced rather than
        # refused: asking for the widest scope should not also require restating the policy it implies.
        if self.scope == 'all':
            object.__setattr__(self, 'typed_spans', 'refine')
        object.__setattr__(self, 'p0_noise_kwargs',
                           None if self.p0_noise_kwargs is None else dict(copy.deepcopy(dict(self.p0_noise_kwargs))))
        # Validated once, here: a malformed ladder mapping must not wait for the first fit.
        ConstantLadderConfig.from_mapping(self.constant_ladder)

    @property
    def ladder(self) -> ConstantLadderConfig | None:
        """The resolved constant-ladder configuration (``None`` = off)."""
        return ConstantLadderConfig.from_mapping(self.constant_ladder)

    @classmethod
    def from_mapping(cls, payload: "RefineConfig | Mapping[str, Any] | None") -> "RefineConfig":
        if payload is None:
            return cls()
        if isinstance(payload, RefineConfig):
            return payload
        payload = dict(payload)
        unknown = sorted(set(payload) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown RefineConfig keys: {unknown}; known: {[f.name for f in fields(cls)]}")
        return cls(**payload)

    def as_dict(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out['p0_noise_kwargs'] = None if self.p0_noise_kwargs is None else dict(self.p0_noise_kwargs)
        out['constant_ladder'] = (dict(self.constant_ladder) if isinstance(self.constant_ladder, Mapping)
                                  else self.constant_ladder)
        return out


PRECISIONS = ('auto', 'bf16', 'fp32')


def native_bf16(device: str) -> bool:
    """Whether ``device`` is a CUDA device with native bf16 arithmetic (compute capability >= 8.0:
    A100, H100/H200, RTX 30xx/40xx). Older cards emulate bf16, slower than fp32, so 'auto' keeps fp32 there."""
    import torch
    dev = torch.device(device)
    if dev.type != 'cuda' or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 8


#: Compute options that no longer exist, each with what to do instead. A mapping that still names one is refused by
#: name rather than as an unknown key.
REMOVED_COMPUTE_KEYS: dict[str, str] = {
    "fused_qk_norm": "no released model has QK-norm layers, so there is nothing to fuse. Drop the key.",
}


@dataclass(frozen=True)
class ComputeConfig:
    """Where and how wide the estimator runs: the torch ``device`` of the transformer, the refiner's
    worker pool (``workers``: ``None`` = every core the process may run on, ``0`` = no multiprocessing) and whether one
    persistent pool is forked BEFORE any CUDA initialization and reused across calls
    (``persistent_pool``; the structural mitigation for the fork-after-CUDA deadlock family).

    ``precision`` is the transformer's arithmetic at inference (encoder, sampler, rescoring):
    ``'auto'`` (default) = bf16 autocast on a CUDA device with native bf16 (compute capability >= 8.0),
    else fp32; ``'bf16'`` demands it (an error where it is not native); ``'fp32'`` keeps full
    precision, e.g. to reproduce results drawn before 0.20. The model is trained under bf16 autocast,
    so bf16 is its training numerics, and inference runs in bf16 by default. Pools drawn
    in different precisions are different protocols and must not be mixed in one comparison.

    ``share_starts``: a worker that has no candidate left takes single starts of the constant fits that are still
    running, so a few long fits do not keep one worker each busy while the others idle. The fits are the same bit for
    bit either way; ``False`` lets every worker calculate its own (to compare times)."""

    device: str = 'cpu'
    workers: int | None = None
    persistent_pool: bool = False
    precision: str = 'auto'
    share_starts: bool = True

    def __post_init__(self) -> None:
        workers: Any = self.workers   # typed Any: mypy does not know int is a numbers.Integral
        if workers is not None and (not isinstance(workers, numbers.Integral) or int(workers) < 0):
            raise TypeError(f"ComputeConfig.workers must be a non-negative integer or None; got {workers!r}")
        object.__setattr__(self, 'device', str(self.device))
        object.__setattr__(self, 'workers', None if workers is None else int(workers))
        object.__setattr__(self, 'persistent_pool', bool(self.persistent_pool))
        object.__setattr__(self, 'share_starts', bool(self.share_starts))
        if self.precision not in PRECISIONS:
            raise ValueError(f"ComputeConfig.precision must be one of {PRECISIONS}; got {self.precision!r}")

    @property
    def resolved_workers(self) -> int:
        return available_cores() if self.workers is None else self.workers

    @property
    def resolved_precision(self) -> str:
        """``'bf16'`` or ``'fp32'``: what inference actually runs in on this device."""
        native = native_bf16(self.device)
        if self.precision == 'bf16' and not native:
            raise ValueError(f"precision='bf16' needs a CUDA device with native bf16 (compute capability >= 8.0); "
                             f"{self.device!r} has none. Use precision='auto' or 'fp32'.")
        return 'bf16' if (self.precision == 'bf16' or (self.precision == 'auto' and native)) else 'fp32'

    @classmethod
    def from_mapping(cls, payload: "ComputeConfig | Mapping[str, Any] | None") -> "ComputeConfig":
        if payload is None:
            return cls()
        if isinstance(payload, ComputeConfig):
            return payload
        payload = dict(payload)
        for key in sorted(set(payload) & set(REMOVED_COMPUTE_KEYS)):
            raise ValueError(f"compute.{key} was removed: {REMOVED_COMPUTE_KEYS[key]}")
        unknown = sorted(set(payload) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown ComputeConfig keys: {unknown}; known: {[f.name for f in fields(cls)]}")
        return cls(**payload)

    def as_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def ranking_from(payload: "RankingConfig | Mapping[str, Any] | str | None") -> RankingConfig:
    """A :class:`RankingConfig` from the config object itself, a mode name (``'mdl'``), a mapping
    (``{'mode': 'mdl', 'mdl_strength': 1e-2}`` -- the spelling ``RankingConfig.as_dict`` writes,
    with ``weights`` / ``metrics`` / ``tie_break`` for the other modes) or ``None`` (the default)."""
    if payload is None:
        return resolve_ranking('mdl')
    if isinstance(payload, RankingConfig):
        return payload
    if isinstance(payload, str):
        return resolve_ranking(payload)
    return RankingConfig.from_dict(payload)


__all__ = ['RefineConfig', 'ComputeConfig', 'RankingConfig', 'ranking_from', 'REFINER_METHODS', 'PRECISIONS', 'native_bf16']
