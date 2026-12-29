"""Canonical candidate-scoring primitives (single source of truth).

These are owned by flash-ansr because the product needs them at *inference* time to score and
rank decode candidates (``flash_ansr.py`` / ``results.py``). They are
also consumed by the comparison baselines and, after the repo split, by ``srbf`` via the
public API. This module collapses the formerly-triplicated
``_compute_fvu`` / ``_normalize_variance`` / ``_score_from_fvu`` copies
(``flash_ansr.py`` + the srbf comparison baselines) onto one definition.

Note on FVU: this is the *scalar-loss* form. The refiner supplies an already-reduced residual
``loss``, so :func:`compute_fvu` divides by the (epsilon-floored) target variance. The *array* form
``fvu(y_true, y_pred)`` lives in the ``srbf`` evaluation metrics and is a
deliberately separate signature for a different call site: the two share the FVU *definition*
(residual / total variance) but are not interchangeable functions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import math

import numpy as np
import warnings

from flash_ansr.utils.skeleton import numeral_value

#: Floor used to keep variance and FVU strictly positive before a division / log.
FLOAT64_EPS: float = float(np.finfo(np.float64).eps)


def normalize_variance(variance: float) -> float:
    """DEPRECATED. Floor ``variance`` at an absolute :data:`FLOAT64_EPS`.

    No longer used by :func:`compute_fvu`: an absolute floor breaks FVU scale-invariance and, for
    tiny-magnitude targets (``var(y) < FLOAT64_EPS``), spuriously rates any candidate as near-perfect
    (the constant-candidate mis-selection bug). Retained only for backward-compatible imports; do not
    use it to normalize an FVU.
    """
    if not np.isfinite(variance):
        return FLOAT64_EPS
    return max(float(variance), FLOAT64_EPS)


def compute_fvu(loss: float, sample_count: int, variance: float) -> float:
    """Scale-invariant Fraction of Variance Unexplained = ``loss / variance`` (== SS_res / SS_tot).

    Mirrors :func:`flash_ansr.eval.metrics.numeric.fvu` on the reduced ``(loss, variance)`` inputs so
    the selection-score FVU agrees with the evaluation FVU. There is deliberately **no absolute
    variance floor**: an absolute floor breaks scale-invariance and, for tiny-magnitude targets
    (``var(y) < FLOAT64_EPS``), would spuriously rate any candidate as near-perfect.

    Edge cases (matching ``numeric.fvu``'s ``safe_divide`` semantics):
    - ``sample_count <= 1``: variance undefined -> return the raw ``loss``.
    - non-finite ``loss`` or ``variance`` -> ``+inf`` (worst; a diverged/invalid fit).
    - ``variance == 0`` (constant/degenerate target): perfect iff residual is exactly zero, else ``+inf``.
      (The signature lacks the target scale, so only an EXACT-zero residual can be deemed perfect; any
      absolute near-zero tolerance would reintroduce the scale-dependence this fix removes.)
    - otherwise -> ``loss / variance``.
    """
    if sample_count <= 1:
        return float(loss)
    loss = float(loss)
    variance = float(variance)
    if not np.isfinite(loss) or not np.isfinite(variance):
        return float('inf')
    if variance <= 0.0:
        return 0.0 if loss == 0.0 else float('inf')
    return loss / variance


def error_unit(y: Any) -> float:
    """The unit of the targets ``y`` in which an absolute error on them is stated: the smallest power of two above the
    largest finite ``|y|``, at most ``2 ** 1023`` (the largest a float holds); 1.0 where no finite target differs from 0."""
    y = np.asarray(y, dtype=float)
    largest = float(np.max(np.abs(y[np.isfinite(y)]), initial=0.0))
    return 1.0 if largest == 0.0 else float(2.0 ** min(int(np.frexp(largest)[1]), 1023))


def same_predictions(one: np.ndarray, other: np.ndarray, y: Any) -> bool:
    """Whether two spellings of a fit predict the targets ``y`` alike, up to rounding: at every point both are finite and
    within 1e-12 of the targets' unit (:func:`error_unit`) plus a relative 1e-9, or both NaN, or the same infinity."""
    return one.shape == other.shape and bool(np.allclose(one, other, rtol=1e-9, atol=1e-12 * error_unit(y), equal_nan=True))


#: simplipy reports complexity in MILLI-bits; `mdl_penalty` is specified per BIT so that its
#: value (1e-2) is legible next to `node_penalty` (0.05) in a config file. 4.5e-6 per
#: milli-bit three lines from 0.05 is a typo waiting to happen. The conversion happens once, here.
MILLIBITS_PER_BIT = 1000.0


def score_from_fvu(
        fvu: float,
        n_nodes: int,
        constant_count: int,
        log_prob: float | None,
        node_penalty: float,
        constants_penalty: float,
        likelihood_penalty: float,
        mdl: float | None = None,
        mdl_penalty: float = 0.0) -> float:
    """Parsimony-penalised selection score ``log10(FVU) + structural penalties`` (lower is better).

    A genuine perfect fit (``fvu == 0``) is floored at :data:`FLOAT64_EPS` so it gets the best FINITE
    score (not ``-inf``). A non-finite or negative FVU is a diverged/invalid candidate and maps to the
    WORST score (``+inf``), NOT the best -- otherwise an invalid candidate would out-rank real fits
    (a ranking inversion). ``log_prob`` contributes ``likelihood_penalty * (-log_prob)`` when finite.
    """
    if fvu == 0.0:
        safe_fvu = FLOAT64_EPS
    elif not np.isfinite(fvu) or fvu < 0.0:
        return float('inf')
    else:
        safe_fvu = max(float(fvu), FLOAT64_EPS)

    likelihood_term = 0.0
    if log_prob is not None and np.isfinite(log_prob):
        likelihood_term = likelihood_penalty * (-float(log_prob))

    # The MDL addend. `mdl` arrives in MILLI-bits (simplipy's native unit, and what the ledger
    # stores); `mdl_penalty` is per BIT. The conversion is explicit and happens exactly here --
    # multiplying the two directly would be wrong by a factor of 1000.
    #
    # UNPRICEABLE CANDIDATES. When `mdl_penalty` is 0 -- the default, and every pre-existing config
    # -- `mdl` is not part of the ranking at all, so a missing price is irrelevant and the term is
    # exactly 0.0: the score stays character-for-character what 0.13.0 produced.
    #
    # When `mdl_penalty` is LIVE, a missing price must never contribute 0. At the calibrated
    # strength a typical candidate pays ~0.63 decades of FVU, so a free pass is not a small mercy --
    # it is a ~4x FVU advantage that would float every unpriceable candidate to the top of the
    # ranking. Such a row maps to +inf instead: it sorts below every priced candidate, and above a
    # diverged fit (whose score is nan), which is the correct relative standing for "fitted, but
    # cannot be judged on the declared criterion". The aggregate case -- NOTHING priceable, so the
    # criterion produced no ranking at all -- is caught by the caller, not here; see
    # `_compile_results_pure`.
    mdl_term = 0.0
    if mdl_penalty != 0.0:
        if mdl is None or not np.isfinite(mdl):
            return float('inf')
        mdl_term = mdl_penalty * (float(mdl) / MILLIBITS_PER_BIT)

    return float(np.log10(safe_fvu)
                 + node_penalty * n_nodes
                 + constants_penalty * max(int(constant_count), 0)
                 + likelihood_term
                 + mdl_term)


def is_constant_token(token: str) -> bool:
    """Return ``True`` if ``token`` denotes a constant in a prefix expression.

    Recognises the ``<constant>`` placeholder, generated ``C_i`` symbols, a small set of named
    literals (signed/unsigned ``0``/``1``, ``np.pi``, ``np.e``, the float specials), any token
    that parses as a Python ``float`` or is a one-token fraction (``4/9``, ``1/1.01``; simplipy
    >= 0.16 writes every number as one token), and the compact ``<float>`` token.
    """
    if token in ('<constant>', '<float>'):
        return True
    if token.startswith('C_') and token[2:].isdigit():
        return True
    if token in {'0', '1', '(-1)', 'np.pi', 'np.e', 'float("inf")', 'float("-inf")', 'float("nan")'}:
        return True
    return numeral_value(token) is not None


def count_constants(expression: Iterable[str] | None) -> int:
    """Count the constant tokens in ``expression`` (``None`` -> ``0``)."""
    if expression is None:
        return 0
    return sum(1 for token in expression if is_constant_token(str(token)))


# --- ranking modes (README, "Candidate ranking") --------------------------------------------------

#: Every metric a ranking may declare, and how to read it off a result row. All are LOWER IS BETTER
#: -- the front construction and the tie-break both assume it, so a "higher is better" metric would
#: have to enter negated. `fvu` is required in every mode: it is the only term that measures fit, and
#: a ranking without it would order candidates purely on shape.
#:
def ranking_fvu(result: Mapping[str, Any]) -> Any:
    """The fit term every ranking reads: ``fvu`` when the candidate predicts every row of the fit, else the
    two-part code over all ``n`` rows with a finite target.

    With missing input values a candidate predicts only the ``n_c`` rows where its own inputs are present. The
    code covers all ``n`` rows: those ``n_c`` under the candidate's residual mean square ``MSE_c``, every other
    row under the variance of the target on all ``n`` rows. On the ``score_row`` scale its data term is
    ``(n_c / n) * log10(MSE_c / var(y))``. A row carries ``coverage = n_c / n`` and ``fvu_all = MSE_c / var(y)``,
    and this returns ``fvu_all ** coverage``, whose ``log10`` is that term, so the scalar score and a ``pareto``
    front read the same quantity. ``fvu`` stays the FVU on the candidate's own rows, which is what is shown.
    A row without ``coverage``, or at coverage 1, is read exactly as before: its ``fvu``.

    A row fitted under error bars of y carries ``wfvu`` (not None): the weighted FVU, chi2 over the weighted
    variance of y (:func:`flash_ansr.refine.weighted_variance`), on the candidate's own rows, and ``wfvu_all``, its
    chi2 per row over the weighted variance of all rows. The ranking then reads those two in place of ``fvu`` and
    ``fvu_all``, under the same coverage rule: a row the candidate cannot predict is coded at the weighted variance.
    ``fvu`` stays the unweighted FVU, for display.
    """
    fvu_key, fvu_all_key = ('fvu', 'fvu_all') if result.get('wfvu') is None else ('wfvu', 'wfvu_all')
    coverage = result.get('coverage')
    if coverage is None or float(coverage) >= 1.0:
        return result.get(fvu_key, np.nan)
    fvu_all = result.get(fvu_all_key)
    if fvu_all is None:
        return float('nan')
    value = float(fvu_all)
    if not np.isfinite(value) or value < 0.0:
        return value
    return max(value, FLOAT64_EPS) ** float(coverage)


#: `mdl` is priced on the REALIZED expression; `n_nodes`, `n_constant_placeholders` and
#: `n_typed_literals` are counted on the EMITTED one. That is deliberate:
#: the two spellings answer different questions, and mixing them silently would be the bug.
RANKING_METRICS: dict[str, Any] = {
    # the FVU on the candidate's rows, or the two-part code over all rows (missing inputs); weighted under error bars
    'fvu': ranking_fvu,
    # BITS, converted from the milli-bit price the row stores, so every weight in `weighted` mode
    # is per natural unit (a node, a constant, a bit, a nat).
    'mdl': lambda r: (None if r.get('mdl') is None else float(r['mdl']) / MILLIBITS_PER_BIT),
    'n_nodes': lambda r: len(r.get('expression', []) or []),
    # The legacy total (placeholders, spans and typed literals alike -- count_constants), read off
    # the row when the worker already counted it.
    'n_constants': lambda r: (r['constant_count'] if r.get('constant_count') is not None
                              else count_constants(r.get('expression'))),
    'n_constant_placeholders': lambda r: sum(1 for t in (r.get('expression') or []) if t == '<constant>'),
    'n_typed_literals': lambda r: sum(1 for t in (r.get('expression') or [])
                                      if t != '<constant>' and _parses_as_float(str(t))),
    'neg_log_prob': lambda r: (None if r.get('log_prob') is None else -float(r['log_prob'])),
}

#: Above this many candidates the pairwise front is refused rather than silently allocating: the
#: domination matrix is 2 * k^2 bytes (8 MB at k=2048, 134 MB here). The doctrine arm draws 1024.
ND_MAX_CANDIDATES = 8192

#: `pareto_rank` on a row that was ranked by the SCALAR mode. Not 0 -- 0 is the best front, and a
#: scalar row must never be mistaken for a front-0 member by a downstream consumer.
PARETO_RANK_NOT_COMPUTED = -1


def _parses_as_float(token: str) -> bool:
    """A numeral token: anything ``float()`` reads, or a one-token fraction (``3/2``, ``1/1.01``)."""
    return numeral_value(token) is not None


class RankingError(ValueError):
    """A ranking could not be produced: the declared criterion ordered nothing."""


#: Mode 1's strength, per BIT of realized-expression description length: one decade of FVU per
#: 100 bits. Chosen from a full-suite sweep (29 catalogs, 6,657 problems): 1e-2 sits at the start of
#: the recovery knee -- held-out recovery 0.2456 -> 0.2416 (48 lost / 21 gained) for a returned
#: expression 31% shorter (14.9 -> 10.3 nodes) whose median description length is 1.11x the law's.
#: The translation of the old `node_penalty = 0.05` into bits (4.5e-3) was the plateau's midpoint;
#: 1e-2 trades 0.4 points of recovery for answers close to the law's length. Not a tuning surface: a run that wants
#: a different weight on `mdl` says so in `weighted` mode, where the number is visible.
#: The FIXED weight of the pre-0.18 default ranking (S0 in the score study): 1e-2 decades of FVU per
#: bit, whatever the support size. Pass ``mdl_strength=MDL_STRENGTH_S0`` to reproduce those numbers.
MDL_STRENGTH_S0 = 1e-2


def two_part_strength(n_points: int) -> float:
    """The two-part code's weight in decades of FVU per bit, for a fit on ``n_points`` support points.

    The default ranking since 0.18 (the score study's S1): the candidate's
    two-part description length ``(n/2) * log2(FVU) + bits``, i.e. the data coded under the
    candidate's residual variance plus the candidate's own price. Divided by ``(n/2) * log2(10)``
    that is ``log10(FVU) + bits * 2 / (n * log2(10))`` -- the same order, on the ``score_row``
    scale, with a weight that FALLS with the support size: more data buys more complexity. At
    n = 60 it equals the old fixed weight of 1e-2; at n = 512 it is 6 times weaker, at n = 16
    4 times stronger.
    """
    n = int(n_points)
    if n < 1:
        raise RankingError(f"the two-part code needs at least one support point; got n_points={n_points!r}")
    return 2.0 / (n * math.log2(10.0))


RANKING_MODES = ('mdl', 'weighted', 'pareto')

#: Metrics a `weighted` ranking may put a weight on: everything in the registry except `fvu`,
#: which is the base term of the score (log10) and not a weighted addend.
WEIGHTABLE_METRICS = tuple(m for m in RANKING_METRICS if m != 'fvu')


@dataclass(frozen=True)
class RankingConfig:
    """The resolved ranking actually in force: one of the three modes with ITS knobs, nothing
    dormant. Built only through :func:`resolve_ranking`, which validates."""

    mode: str
    mdl_strength: float | None = None                 # 'mdl' only; None = the two-part code (n-scaled)
    weights: Mapping[str, float] = field(default_factory=dict)   # 'weighted' only
    metrics: tuple[str, ...] = ()                     # 'pareto' only
    tie_break: str | None = None                      # 'pareto' only

    @property
    def two_part(self) -> bool:
        """``mdl`` mode with the two-part code (the default): the per-bit weight depends on the fit's
        support size, so the weights come from :meth:`weights_for`, never from a constant."""
        return self.mode == 'mdl' and self.mdl_strength is None

    def weights_for(self, n_points: int | None) -> dict[str, float]:
        """The scalar addends this ranking applies to a fit on ``n_points`` FINITE support points
        (empty for `pareto`, whose score is nan). Only the two-part code reads ``n_points``."""
        if self.mode == 'mdl':
            if self.mdl_strength is not None:
                return {'mdl': float(self.mdl_strength)}
            if n_points is None:
                raise RankingError(
                    "the two-part code's weight depends on the support size: pass n_points "
                    "(RankingConfig.weights_for / order_rows(n_points=...)), or fix mdl_strength.")
            return {'mdl': two_part_strength(n_points)}
        if self.mode == 'weighted':
            return {k: float(v) for k, v in self.weights.items()}
        return {}

    @property
    def effective_weights(self) -> dict[str, float]:
        """The scalar addends of a ranking that does not depend on the support size (a fixed
        ``mdl_strength``, `weighted`, `pareto`); the two-part code raises: use :meth:`weights_for`."""
        return self.weights_for(None)

    def as_dict(self) -> dict[str, Any]:
        """Plain, picklable, YAML-able record of the resolved values -- what provenance stores.
        ``mdl_strength: None`` records the two-part code."""
        out: dict[str, Any] = {'mode': self.mode}
        if self.mode == 'mdl':
            out['mdl_strength'] = None if self.mdl_strength is None else float(self.mdl_strength)
        elif self.mode == 'weighted':
            out['weights'] = {k: float(v) for k, v in sorted(self.weights.items())}
        else:
            out['metrics'] = list(self.metrics)
            out['tie_break'] = self.tie_break
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RankingConfig":
        payload = dict(payload)
        mode = payload.pop('mode', None)
        if mode is None:
            raise ValueError("a ranking record must carry 'mode'")
        cfg = resolve_ranking(
            mode,
            mdl_strength=payload.pop('mdl_strength', None),
            weights=payload.pop('weights', None),
            metrics=payload.pop('metrics', None),
            tie_break=payload.pop('tie_break', None),
        )
        if payload:
            raise ValueError(f"unknown keys in ranking record: {sorted(payload)}")
        return cfg


def resolve_ranking(
        mode: str = 'mdl',
        *,
        mdl_strength: float | None = None,
        weights: Mapping[str, float] | None = None,
        metrics: Sequence[str] | None = None,
        tie_break: str | None = None) -> RankingConfig:
    """Validate a ranking request and fill the defaults OF ITS MODE. Raises on anything unrecognised.

    Every knob belongs to exactly one mode, and passing a knob to another mode raises rather than
    being ignored: a `ranking_weights` typed next to `ranking_mode='mdl'` would otherwise lie
    dormant until someone flipped the mode, and a `ranking_metrics` typo would wait for the first
    pareto run. The user-facing spellings are ``ranking_mode``, ``mdl_strength``,
    ``ranking_weights``, ``ranking_metrics`` and ``ranking_tie_break`` (the ``FlashANSR`` parameters in
    docs/api.md).
    """
    if mode not in RANKING_MODES:
        raise ValueError(f"unknown ranking_mode {mode!r}; expected one of {RANKING_MODES}")

    def _refuse(name: str, value: Any, owner: str) -> None:
        if value is not None:
            raise ValueError(
                f"{name} belongs to ranking_mode={owner!r} and was given with ranking_mode={mode!r}; "
                f"it would be silently ignored. Drop it, or switch the mode.")

    if mode == 'mdl':
        _refuse('ranking_weights', weights, 'weighted')
        _refuse('ranking_metrics', metrics, 'pareto')
        _refuse('ranking_tie_break', tie_break, 'pareto')
        if mdl_strength is None:
            return RankingConfig(mode='mdl', mdl_strength=None)        # the two-part code (default)
        strength = float(mdl_strength)
        if not np.isfinite(strength) or strength < 0.0:
            raise ValueError(f"mdl_strength must be a finite non-negative number of decades per bit; got {mdl_strength!r}")
        return RankingConfig(mode='mdl', mdl_strength=strength)

    if mode == 'weighted':
        _refuse('mdl_strength', mdl_strength, 'mdl')
        _refuse('ranking_metrics', metrics, 'pareto')
        _refuse('ranking_tie_break', tie_break, 'pareto')
        resolved = {str(k): float(v) for k, v in dict(weights or {}).items()}
        unknown = sorted(set(resolved) - set(WEIGHTABLE_METRICS))
        if unknown:
            raise ValueError(
                f"unknown ranking_weights {unknown}; weightable metrics: {sorted(WEIGHTABLE_METRICS)}"
                + (" ('fvu' is the base term of the score, not a weighted addend)" if 'fvu' in unknown else ""))
        for k, v in resolved.items():
            if not np.isfinite(v):
                raise ValueError(f"ranking_weights[{k!r}] must be finite; got {v!r}")
        return RankingConfig(mode='weighted', weights=resolved)

    # pareto
    _refuse('mdl_strength', mdl_strength, 'mdl')
    _refuse('ranking_weights', weights, 'weighted')
    declared = tuple(str(m) for m in (metrics if metrics is not None else ('fvu', 'n_nodes')))
    unknown = sorted(set(declared) - set(RANKING_METRICS))
    if unknown:
        raise ValueError(f"unknown ranking_metrics {unknown}; known metrics: {sorted(RANKING_METRICS)}")
    if len(set(declared)) != len(declared):
        raise ValueError(f"ranking_metrics repeats a metric: {declared}")
    if 'fvu' not in declared:
        raise ValueError(
            "ranking_metrics must contain 'fvu': it is the only term that measures FIT, and a front "
            "without it would order candidates on shape alone.")
    # The tie-break may name a metric OUTSIDE the declared set -- that is deliberate:
    # ordering within a front is a separate question from which axes define the front.
    tb = 'fvu' if tie_break is None else str(tie_break)
    if tb not in RANKING_METRICS:
        raise ValueError(f"unknown ranking_tie_break {tb!r}; known metrics: {sorted(RANKING_METRICS)}")
    return RankingConfig(mode='pareto', metrics=declared, tie_break=tb)


def score_row(result: Mapping[str, Any], weights: Mapping[str, float]) -> float:
    """The scalar score of one result row under `weights` (the `effective_weights` of a resolved
    `mdl` or `weighted` ranking): ``log10(fvu) + sum_k w_k * m_k``, where ``fvu`` is :func:`ranking_fvu` (the row's
    ``fvu`` unless it was fitted on part of the rows or under error bars of y).

    Routed through :func:`score_from_fvu` for the four terms it knows (nodes, constants,
    likelihood, mdl) so the frozen 0.13 behaviour -- the eps floor, +inf for a non-finite or
    negative fvu, +inf for an unpriced row under a live mdl weight -- is inherited rather than
    re-implemented; the two count metrics it does not know are plain addends. Adding ``0.0``
    leaves a float bit-identical, so an absent weight changes nothing.
    """
    fvu = ranking_fvu(result)
    expression = result.get('expression') or []
    constant_count = result.get('constant_count')
    if constant_count is None:
        constant_count = count_constants(expression)
    base = score_from_fvu(
        float(fvu),
        len(expression),
        int(constant_count),
        result.get('log_prob'),
        float(weights.get('n_nodes', 0.0)),
        float(weights.get('n_constants', 0.0)),
        float(weights.get('neg_log_prob', 0.0)),
        result.get('mdl'),
        float(weights.get('mdl', 0.0)),
    )
    extra = 0.0
    for name in ('n_constant_placeholders', 'n_typed_literals'):
        w = float(weights.get(name, 0.0))
        if w != 0.0:
            extra += w * float(RANKING_METRICS[name](result))
    return base + extra


def objective_vector(results: list[dict[str, Any]], metrics: tuple[str, ...]) -> np.ndarray:
    """(n_candidates, n_metrics) of finite objective values; unrankable entries become +inf.

    +inf, not nan: a candidate that cannot be measured on an axis must LOSE on that axis rather than
    poison every comparison it takes part in (nan compares False both ways, which would silently
    make such a row non-dominated and float it into front 0).
    """
    out = np.full((len(results), len(metrics)), np.inf, dtype=float)
    for j, name in enumerate(metrics):
        read = RANKING_METRICS[name]
        for i, r in enumerate(results):
            v = read(r)
            if v is None:
                continue
            v = float(v)
            if np.isfinite(v):
                out[i, j] = v
    return out


def non_dominated_ranks(V: np.ndarray) -> np.ndarray:
    """Front index per row (0 = non-dominated), by repeated peeling.

    Memory is 2*k^2 bytes rather than k^2*m: the domination matrix accumulates PER OBJECTIVE instead
    of materialising an (k, k, m) comparison tensor.
    """
    n = V.shape[0]
    if n > ND_MAX_CANDIDATES:
        raise RankingError(
            f"non-dominated ranking refused for {n} candidates (limit {ND_MAX_CANDIDATES}): the "
            f"pairwise front is quadratic. Use ranking_mode='mdl' or 'weighted', or reduce `draws`.")
    if n == 0:
        return np.zeros(0, dtype=int)

    le = np.ones((n, n), dtype=bool)      # i is <= j on every objective
    lt = np.zeros((n, n), dtype=bool)     # i is <  j on at least one
    for j in range(V.shape[1]):
        col = V[:, j]
        le &= col[:, None] <= col[None, :]
        lt |= col[:, None] < col[None, :]
    dominates = le & lt                    # i dominates j

    ranks = np.full(n, -1, dtype=int)
    alive = np.ones(n, dtype=bool)
    front = 0
    while alive.any():
        # rows are already restricted to alive dominators, so a second mask would misbroadcast
        dominated_by_alive = dominates[alive, :].any(axis=0)
        current = alive & ~dominated_by_alive
        if not current.any():          # every survivor dominates another: cycle-free math says
            current = alive.copy()     # impossible, but never loop forever on a numeric surprise
        ranks[current] = front
        alive &= ~current
        front += 1
    # An all-unrankable pool peels as one front; callers that need "nothing ordered" raise on that
    # separately. Never return 0 fronts.
    return ranks


def order_rows(rows: list[dict[str, Any]], ranking: "RankingConfig", n_points: int | None = None) -> list[dict[str, Any]]:
    """Score and ORDER candidate rows under ``ranking`` -- the one ordering rule of the library.

    Every row is a mapping with the ranking metrics' inputs (``fvu``, ``mdl`` in milli-bits,
    ``expression`` tokens, ``constant_count``, ``log_prob``). Rows that carry a ``score`` key are
    re-scored in place (``nan`` when ``fvu`` is not finite); ``pareto_rank`` is written on every
    row (``PARETO_RANK_NOT_COMPUTED`` under a scalar mode). The returned list is a new, sorted list
    of the same row objects: score ascending, nan last, then the SHORTER emitted expression, then the
    token tuple -- a total, completion-order-independent order (the length key is the project's own
    thesis applied to exact score ties; the lexicographic key only keeps the order total).

    The estimator orders its refined result rows with this, and :meth:`FitResult.rerank` orders
    candidate views with it, so a re-rank offline reproduces the live run bit for bit.

    Raises
    ------
    RankingError
        If the declared criterion weighs ``mdl`` but NO row could be priced (the ranking would then
        be decided by the token tie-break alone). A single unpriceable row does not raise.
    """
    if not rows:
        return []
    weights = ranking.weights_for(n_points)          # the two-part code needs the support size
    mdl_weight = float(weights.get('mdl', 0.0))
    if mdl_weight != 0.0 and ranking.mode != 'pareto':
        priceable = sum(1 for r in rows if r.get('mdl') is not None and np.isfinite(r.get('mdl', np.nan)))
        if priceable == 0:
            raise RankingError(
                f"ranking_mode={ranking.mode!r} weighs mdl at {mdl_weight} per bit but none of the "
                f"{len(rows)} candidates could be priced, so the ranking would be decided by the "
                f"expression-token tie-break alone. Check the simplipy engine and the refine "
                f"worker's pricer, or rank without mdl.")
    # `mdl` is read through, never recomputed: the pricer ran on the REALIZED expression in the
    # refine worker, and recomputing here would price the EMITTED spelling and score a different
    # quantity from the one the ledger records.
    for r in rows:
        if 'score' in r:
            if r.get('constant_count') is None:
                r['constant_count'] = int(count_constants(r.get('expression', [])))
            r['score'] = score_row(r, weights) if np.isfinite(r.get('fvu', np.nan)) else np.nan
    if ranking.mode == 'pareto':
        metrics, tie_break = ranking.metrics, ranking.tie_break
        V = objective_vector(rows, metrics)
        if 'mdl' in metrics:
            blind = int(np.isinf(V[:, metrics.index('mdl')]).sum())
            if blind == len(rows):
                raise RankingError(
                    f"'mdl' is a declared front metric but none of the {len(rows)} candidates "
                    f"could be priced, so that axis ordered nothing.")
            if blind:
                warnings.warn(
                    f"{blind} of {len(rows)} candidates could not be priced; they lose the "
                    f"'mdl' axis rather than being dropped.", RuntimeWarning, stacklevel=2)
        ranks = non_dominated_ranks(V)
        read_tie = RANKING_METRICS[tie_break] if tie_break is not None else None
        for r, rank in zip(rows, ranks):
            r['pareto_rank'] = int(rank)
            r['score'] = np.nan

        def _tie_value(r: dict[str, Any]) -> float:
            v = read_tie(r)
            if v is None:
                return float('inf')
            v = float(v)
            return v if np.isfinite(v) else float('inf')

        return list(sorted(rows, key=lambda x: (x['pareto_rank'], _tie_value(x), tuple(map(str, x.get('expression', []))))))
    for r in rows:
        r['pareto_rank'] = PARETO_RANK_NOT_COMPUTED
    return list(sorted(rows, key=lambda x: (
        x['score'] if not np.isnan(x['score']) else float('inf'),
        np.isnan(x['score']),
        len(x.get('expression', [])),
        tuple(map(str, x.get('expression', []))),
    )))
