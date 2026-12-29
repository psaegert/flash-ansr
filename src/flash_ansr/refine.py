"""Constant refinement: fitting the numeric constants of a proposed expression skeleton.

The :class:`Refiner` takes an expression skeleton with constant placeholders and optimizes those
constants against ``(X, y)`` data using SciPy least-squares / minimize backends, raising
:class:`ConvergenceError` when no restart converges. Given error bars of y it fits by weighted least
squares instead (:func:`y_sigma`, :func:`weighted_residual`).
"""
import importlib
import re
import math
from collections.abc import Iterable, Sequence
from typing import Literal, Callable, Any
import warnings

import numpy as np
import torch
from scipy.optimize import curve_fit, minimize, OptimizeWarning, least_squares, leastsq

from simplipy import SimpliPyEngine

from simplipy import masking
from simplipy.utils import explicit_constant_placeholders as identify_constants, is_constant_placeholder
from symbolic_data.token_ops import apply_variable_mapping
from flash_ansr.utils.skeleton import fraction_float
from flash_ansr.utils.tensor_ops import pad_input_set


class ConvergenceError(Exception):
    """Raised when constant refinement fails to converge for an expression (all restarts failed)."""
    pass


_VARIABLE_TOKEN = re.compile(r"x(\d+)$")


def used_columns(expression: Sequence[Any]) -> set[int]:
    """The input columns (0-based) an expression in the ``x1, x2, ...`` naming reads."""
    return {int(match.group(1)) - 1 for token in expression if (match := _VARIABLE_TOKEN.match(str(token)))}


def candidate_rows(expression: Sequence[Any], X: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """The row mask of :func:`candidate_view`: the rows where y and every variable the candidate reads are present.
    ``None`` when X has no NaN (every row)."""
    X = np.asarray(X)
    if not np.isnan(X).any():
        return None
    used = sorted(k for k in used_columns(expression) if k < X.shape[1])
    rows = np.all(np.isfinite(np.asarray(y).reshape(len(X), -1)), axis=-1)
    if used:
        rows &= np.all(np.isfinite(X[:, used]), axis=-1)
    return rows


def candidate_view(expression: Sequence[Any], X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows a candidate can be fitted on when some input values are missing (NaN): those where y and every
    variable the candidate reads are present (:func:`candidate_rows`). A NaN left in a column it does not read
    becomes 0.0, so it never reaches an expression. Returns ``(X, y)`` unchanged when X has no NaN."""
    X = np.asarray(X)
    rows = candidate_rows(expression, X, y)
    if rows is None:
        return X, y
    X = X[rows].copy()
    X[np.isnan(X)] = 0.0
    return X, np.asarray(y)[rows]


#: Whether the error bars of y weight the constant fit and the ranking (``RefineConfig.error_weights``): ``'auto'``
#: weights whenever ``fit(y_err=)`` gives bars, ``'off'`` never (the bars then reach the encoder only).
ErrorWeights = Literal['auto', 'off']
ERROR_WEIGHTS: tuple[str, ...] = ('auto', 'off')


def as_y_bars(y_bars: Any, n: int) -> np.ndarray:
    """``(n, 2)`` lower and upper bars of y from a scalar (one bar for every point), a per-point ``(n,)`` symmetric
    bar or an ``(n, 2)`` array of ``[lower, upper]`` per point (the y part of
    :func:`flash_ansr.data.error_bars.bars_from_user`). Copies."""
    bars = np.asarray(y_bars, dtype=np.float64)
    if bars.ndim == 0:
        return np.full((n, 2), float(bars))
    if bars.shape == (n,):
        return np.stack([bars, bars], axis=1)
    if bars.shape == (n, 2):
        return bars.copy()
    raise ValueError(f"y_bars: expected a scalar, ({n},) or ({n}, 2) [lower, upper], got shape {bars.shape}")


def y_sigma(y_bars: Any, y: np.ndarray) -> np.ndarray:
    """The sigma a weighted fit divides each residual by: ``(n, 2)``, per row the sigma for a model at or below the
    point (column 0) and for a model above it (column 1).

    A model below the point faces the point's lower bar, a model above it the upper bar. Where that bar is not usable
    (zero, NaN or missing: an empty bin of a Poisson histogram has a lower bar of 0), the other side's bar is used.
    The normalized residual ``(f - y) / sigma`` is then continuous at ``f = y``, where it is 0 on either side, so it
    works inside a least-squares residual function (:func:`weighted_residual`).

    Every row with a finite y needs at least one usable side (finite and > 0); a ValueError names the count of rows
    without one. A row with a non-finite y is not fitted and gets NaN. ``y_bars`` is anything :func:`as_y_bars`
    reads; a negative bar is refused.
    """
    y_flat = np.asarray(y, dtype=np.float64)
    n = int(y_flat.shape[0])
    finite_y = np.all(np.isfinite(y_flat.reshape(n, -1)), axis=-1)
    bars = as_y_bars(y_bars, n)
    if np.any(bars < 0.0):
        raise ValueError("error bars must be non-negative (NaN marks a point without a bar)")
    lower, upper = bars[:, 0], bars[:, 1]
    lower_ok = np.isfinite(lower) & (lower > 0.0)
    upper_ok = np.isfinite(upper) & (upper > 0.0)
    unusable = finite_y & ~lower_ok & ~upper_ok
    if unusable.any():
        raise ValueError(
            f"y_err: {int(unusable.sum())} row(s) with a finite y have no usable error bar (both sides zero, NaN or "
            f"missing), and the weighted fit divides each residual by its bar. Give those rows a positive bar on at "
            f"least one side, or set RefineConfig(error_weights='off') to fit without weights (the bars then reach "
            f"the encoder only).")
    sigma = np.stack([np.where(lower_ok, lower, upper), np.where(upper_ok, upper, lower)], axis=1)
    sigma[~finite_y] = np.nan
    return sigma


def uniform_sigma(sigma: np.ndarray | None) -> float | None:
    """The one sigma of every row when :func:`y_sigma` gives each row with a finite y the same sigma on both sides (a
    scalar error bar, or equal per-point bars), else None. Weighting by it divides every squared residual by the same
    ``sigma ** 2``: the weighted fit is the unweighted one, and chi2 is the residual sum of squares over ``sigma ** 2``."""
    if sigma is None:
        return None
    rows = np.asarray(sigma, dtype=np.float64)
    rows = rows[np.all(np.isfinite(rows), axis=-1)]
    if rows.size == 0 or not np.all(rows == rows.flat[0]):
        return None
    return float(rows.flat[0])


def weighted_residual(diff: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """The normalized residual ``(f - y) / sigma`` for ``diff = f - y`` and :func:`y_sigma`'s ``(n, 2)`` sigma: the
    upper side's sigma where the model lies above the point (``diff > 0``), the lower side's elsewhere."""
    return diff / np.where(diff > 0, sigma[:, 1], sigma[:, 0])


def weighted_variance(y: np.ndarray, sigma: np.ndarray) -> float:
    """The weighted FVU's normaliser per row: the mean over the rows with a finite y of
    ``((y_i - ybar_w) / sigma_bar_i) ** 2``, where ``sigma_bar_i`` is the mean of the row's two sides of
    :func:`y_sigma` (the mean of the usable bars) and ``ybar_w`` the mean of y weighted by ``1 / sigma_bar ** 2``.

    The weighted analogue of ``var(y)``: a candidate's weighted FVU is its chi2 per row over this, and with one bar
    for every point this is ``var(y) / bar ** 2``, so the weighted FVU equals the unweighted one. NaN with fewer
    than two such rows.

    Under asymmetric bars the two differ on purpose: chi2 divides each residual by the side it falls on
    (:func:`weighted_residual`), while this normaliser uses the mean of the two sides. So the constant model
    ``ybar_w`` does not score a weighted FVU of exactly 1 there; that is expected, not a bug."""
    y_flat = np.asarray(y, dtype=np.float64).reshape(-1)
    sigma = np.asarray(sigma, dtype=np.float64)
    sigma_bar = 0.5 * (sigma[:, 0] + sigma[:, 1])
    rows = np.isfinite(y_flat) & np.isfinite(sigma_bar)
    if int(rows.sum()) <= 1:
        return float('nan')
    y_rows, s_rows = y_flat[rows], sigma_bar[rows]
    w = 1.0 / s_rows ** 2
    y_mean = float(np.sum(w * y_rows) / np.sum(w))
    return float(np.mean(((y_rows - y_mean) / s_rows) ** 2))


def _levenberg_marquardt(residuals: Callable[[np.ndarray], np.ndarray], p0: np.ndarray,
                         optimizer_kwargs: dict) -> tuple[np.ndarray, np.ndarray]:
    """``curve_fit_lm`` for a weighted fit: MINPACK's Levenberg-Marquardt (``scipy.optimize.leastsq``, the routine
    ``curve_fit`` runs for ``method='lm'``) on the given residual function, the normalized residual (or, under one
    sigma for every row, the plain one). ``curve_fit`` takes one fixed ``sigma`` per point and cannot follow a sigma
    that depends on the residual's sign, so it is called on the residual function instead. Fails as ``curve_fit``
    does (RuntimeError) when MINPACK finds no solution. The covariance is ``(J^T J)^-1`` of that residual (for the
    normalized one ``curve_fit``'s with ``absolute_sigma=True``), inf where singular."""
    popt, cov_x, _info, message, status = leastsq(residuals, p0, full_output=True, **optimizer_kwargs)
    if status not in (1, 2, 3, 4):
        raise RuntimeError(f"Optimal parameters not found: {message}")
    popt = np.atleast_1d(np.asarray(popt, dtype=float))
    pcov = np.full((popt.size, popt.size), np.inf) if cov_x is None else np.asarray(cov_x)
    return popt, pcov


def fit_sort_key(fit: tuple) -> tuple[bool, float]:
    """Order ``(constants, cov, loss)`` triples by loss, sinking non-finite losses LAST.

    NaN compares False against everything, so ``sorted(key=loss)`` is a partial no-op on a
    list containing one: a leading NaN stays at index 0 and the finite entries behind it are
    not ordered either (``[nan, 3.0, nan, 1e-9, 0.5]`` sorts to ``[nan, 3.0, nan, 1e-9, 0.5]``).
    Index 0 then holds a DIVERGENT restart while an exact fit sits further down -- measured on
    the shipped Refiner: 73/298 refinements of `* <constant> log - x1 <constant>` reported
    loss=NaN (fvu=+inf, score=+inf, ranked last) while holding a 0.0 fit in the same list.

    A restart that diverges out of an operator's domain is a normal, expected outcome of
    multi-start optimization; it must be ranked worst, not treated as an unorderable value.
    """
    loss = float(fit[-1])
    finite = bool(np.isfinite(loss))
    return (not finite, loss if finite else 0.0)


RefineScope = Literal['placeholders', 'fittable', 'all']

#: Which literals of a candidate the refiner is allowed to move: the
#: model PREDICTS the typed literals (pow exponents, rootn indices -- the ones whose value fixes
#: the DOMAIN, not the magnitude) and the refiner fits the rest. ``'fittable'`` is that doctrine:
#: every ``<constant>`` slot plus every spelled literal simplipy's ``mask_fittable`` policy would
#: abstract; typed literals stay verbatim. ``'placeholders'`` fits ONLY the slots (every spelled
#: literal is verbatim, typed or not); ``'all'`` frees every literal including the typed ones,
#: whatever their spelling (``2``, ``-2``, ``2.5`` and ``3/2`` alike).
DEFAULT_REFINE_SCOPE: RefineScope = 'fittable'


def fit_effort(length: int, n_constants: int) -> int:
    """How long an expression of ``length`` tokens with ``n_constants`` constants takes to fit, as a rank before the
    fit: one evaluation costs its length, and a step of the optimizer evaluates it once per constant and takes about
    as many steps as it has constants. Only when, and by which worker, a candidate is fitted follows from it."""
    return length * (n_constants + 1) ** 2


def refinement_slots(expression: list[str], simplipy_engine: SimpliPyEngine,
                     refine_scope: RefineScope = DEFAULT_REFINE_SCOPE) -> list[int]:
    """Token indices of ``expression`` that become fitted constants under ``refine_scope``,
    in order of appearance -- the ONE definition shared by the refiner (which symbolizes
    exactly these tokens) and the inference harness (which seeds ``p0`` per slot in the same
    order). Placeholders (``<constant>`` / ``C_i``) are always slots; spelled literals are
    slots per the scope's simplipy masking policy (``mask_fittable`` / ``mask_all``); special
    constants (``np.pi``, ``np.e``) follow the same policy as any other literal site.
    """
    if refine_scope not in ('placeholders', 'fittable', 'all'):
        raise ValueError(f"refine_scope must be 'placeholders', 'fittable' or 'all'; got {refine_scope!r}")
    slots = [i for i, tok in enumerate(expression) if is_constant_placeholder(tok)]
    if refine_scope == 'placeholders':
        return slots
    policy = masking.mask_fittable if refine_scope == 'fittable' else masking.mask_all
    for index, value, role in masking.literal_sites(list(expression), simplipy_engine):
        if policy(value, role) is not None:
            slots.append(index)
    return sorted(set(slots))


def literal_value(token: str) -> float:
    """Numeric value of a spelled literal site: plain int/float, one-token rational
    (``3/2``, read as its nearest float, :func:`~flash_ansr.utils.skeleton.fraction_float`)
    or a special constant."""
    if token == 'np.pi':
        return float(np.pi)
    if token == 'np.e':
        return float(np.e)
    try:
        return float(token)
    except ValueError:
        numerator, _, denominator = token.partition('/')
        return fraction_float(numerator, denominator)


#: What happens to a literal the model PREDICTED in a TYPED position -- a ``pow`` exponent or a
#: ``rootn`` index, the literals whose value fixes the DOMAIN rather than the magnitude.
#:
#: Post-processing hands the refiner the candidate as the model stated it (a literal where it
#: spelled a number, a ``<constant>`` where it masked one), so ``refine_scope='fittable'`` already
#: keeps a spelled exponent verbatim. ``'freeze'`` is therefore the name of that behaviour rather
#: than an extra step; the policy only has to ACT for the arms that depart from it.
#:
#: * ``'freeze'``           -- the predicted typed literal stays VERBATIM; the fittable constants
#:                            are refined, seeded at their predictions where the model gave them.
#: * ``'freeze_then_free'`` -- ``'freeze'``, and additionally a DUPLICATE of the candidate refit
#:                            with the typed literals thawed, seeded at the predicted exponent and
#:                            at the frozen round's fitted optimum for the rest. Both stand in the
#:                            pool; the ranking decides. THE DEFAULT: freezing is right wherever the
#:                            prediction is an exact integer (99.6 % of 24,238 spelled typed
#:                            literals measured on the T8-20M pools) and the duplicate is the
#:                            insurance for the rest, where a power law's exponent is a genuine
#:                            float.
#: * ``'refine'``           -- thaw every typed literal before the first fit: the pre-2026-09-12
#:                            behaviour, kept as the control arm. On ``y = (x - 0.7)**2`` sampled
#:                            across the shift this loses the candidate outright -- the first
#:                            finite-difference step off the even integer makes
#:                            ``negative ** non-integer`` nan on half the points and every restart
#:                            fails.
#: * ``'combinations'``     -- one duplicate per SUBSET of the typed literals (deferred: the
#:                            enumeration is implemented and unit-tested, no run has used it).
TypedSpanPolicy = Literal['refine', 'freeze', 'freeze_then_free', 'combinations']
TYPED_SPAN_POLICIES: tuple[str, ...] = ('refine', 'freeze', 'freeze_then_free', 'combinations')
DEFAULT_TYPED_SPAN_POLICY: TypedSpanPolicy = 'freeze_then_free'

#: The roles simplipy's ``mask_fittable`` KEEPS. Named once so the freeze/thaw pair and the
#: masking policy cannot drift apart: a role added to one is added to the other.
TYPED_ROLES = (masking.Role.EXPONENT, masking.Role.ROOT_INDEX, masking.Role.ORDER)  # SimpliPy 0.15 adds the Bessel order

#: Symbolic in the tagged canonical dialect (contract A3) -- not predicted numbers, so the
#: freeze/thaw pair leaves them alone in EITHER direction.
SPECIAL_CONSTANT_TOKENS = ('np.pi', 'np.e')


def literal_token(value: float) -> str:
    """Spell a float64 as the simplipy literal token that reads back to it EXACTLY.

    The inverse of :func:`literal_value` for the spellings the freeze path produces: an integral
    value takes the integer spelling the canon uses (``2``, not ``2.0``) and everything else takes
    ``repr``, which round-trips float64 by construction. A non-finite value has no literal spelling
    -- ``inf``/``nan`` are reserved numeric spellings simplipy's role walk refuses (H-007) -- and
    raises rather than producing a token the engine would reject later.
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value!r} has no simplipy literal spelling")
    if number.is_integer() and abs(number) < 1e16:
        return str(int(number))
    return repr(number)


def typed_literal_sites(expression: Sequence[str], simplipy_engine: SimpliPyEngine) -> list[tuple[int, float]]:
    """``(index, value)`` of every SPELLED literal of ``expression`` in a typed position.

    The literals ``refine_scope='fittable'`` keeps verbatim, read from the ONE authority on roles
    (``masking.literal_sites``); ``np.pi``/``np.e`` are excluded -- they are symbolic, not
    predicted numbers. Raises whatever the role walk raises on a malformed expression.
    """
    return [(index, literal_value(value))
            for index, value, role in masking.literal_sites(list(expression), simplipy_engine)
            if role in TYPED_ROLES and value not in SPECIAL_CONSTANT_TOKENS]


def thaw_typed_literals(expression: Sequence[str], simplipy_engine: SimpliPyEngine,
                        subset: Sequence[int] | None = None) -> tuple[list[str], dict[int, float]]:
    """Every typed literal of ``expression`` back to a ``<constant>`` slot, with its value.

    The second round of ``'freeze_then_free'``: the exponent becomes fittable again, seeded at the
    value it was frozen at. ``subset`` selects WHICH typed sites to thaw by token index (the
    ``'combinations'`` policy enumerates these); ``None`` thaws all of them. Returns
    ``(expression, {slot index: the value it carried})``, and ``(expression, {})`` when there is
    nothing to thaw or the role walk cannot read the expression.
    """
    try:
        sites = typed_literal_sites(expression, simplipy_engine)
    except Exception:  # noqa: BLE001
        return list(expression), {}
    if subset is not None:
        allowed = set(int(i) for i in subset)
        sites = [(index, value) for index, value in sites if index in allowed]
    if not sites:
        return list(expression), {}
    thawed = list(expression)
    for index, _ in sites:
        thawed[index] = '<constant>'
    if not simplipy_engine.is_valid(thawed):
        return list(expression), {}
    return thawed, dict(sites)


#: What happens to a value the model WROTE at a fittable site (a coefficient, a shift, a factor it
#: spelled as an integer, a fraction or the ``pi`` symbol instead of a placeholder).
#:
#: * ``'refine'``           -- the value is a fitted constant like any placeholder; a candidate that
#:                            also has placeholders is fitted by the ordinary multi-restart search, so
#:                            the written value is not used as a start. THE DEFAULT (unchanged
#:                            behaviour for models that write few values).
#: * ``'freeze_then_free'`` -- a cascade for models that write exact values where they mean them.
#:                            Round one fits the placeholders only, every written value VERBATIM
#:                            (``refine_scope='placeholders'``; a candidate without placeholders is
#:                            then evaluated as written, without an optimizer). Round two is a
#:                            DUPLICATE with the written values freed: one start, seeded at round one's
#:                            optimum for the placeholders and at the written value for each value, and
#:                            no restarts after it. Both stand in the pool and the ranking decides: a
#:                            freed value replaces the written one only where the data pay for its
#:                            extra digits. The typed thaw (``typed_spans``) then starts from whichever
#:                            of the two rounds scores better. Needs ``refine_scope='fittable'``.
ValueSpanPolicy = Literal['refine', 'freeze_then_free']
VALUE_SPAN_POLICIES: tuple[str, ...] = ('refine', 'freeze_then_free')
DEFAULT_VALUE_SPAN_POLICY: ValueSpanPolicy = 'refine'


def written_value_sites(expression: Sequence[str], simplipy_engine: SimpliPyEngine) -> list[tuple[int, float]]:
    """``(index, value)`` of every value written at a FITTABLE site of ``expression``.

    These are the spelled literals ``refine_scope='fittable'`` fits and ``'placeholders'`` keeps:
    the slots of the one scope that are not slots of the other, read from the same definition
    (:func:`refinement_slots`). Typed literals (exponents, root indices, orders) are not among
    them. Raises whatever the role walk raises on a malformed expression.
    """
    placeholders = set(refinement_slots(list(expression), simplipy_engine, 'placeholders'))
    return [(index, literal_value(expression[index]))
            for index in refinement_slots(list(expression), simplipy_engine, 'fittable')
            if index not in placeholders]


def typed_thaw_subsets(expression: Sequence[str], simplipy_engine: SimpliPyEngine,
                       policy: TypedSpanPolicy) -> list[tuple[int, ...]]:
    """The typed-site subsets a policy asks to refit, frozen round EXCLUDED (it is the parent).

    ``'freeze_then_free'`` asks for one duplicate with everything thawed; ``'combinations'`` asks
    for every non-empty subset -- ``2**k - 1`` duplicates for ``k`` typed literals, which is why
    it is deferred. ``'refine'`` and ``'freeze'`` ask for none.
    """
    if policy not in ('freeze_then_free', 'combinations'):
        return []
    try:
        indices = [index for index, _ in typed_literal_sites(expression, simplipy_engine)]
    except Exception:  # noqa: BLE001
        return []
    if not indices:
        return []
    if policy == 'freeze_then_free':
        return [tuple(indices)]
    subsets: list[tuple[int, ...]] = []
    for mask in range(1, 1 << len(indices)):
        subsets.append(tuple(index for position, index in enumerate(indices) if mask >> position & 1))
    return subsets


class Refiner:
    '''
    Refine the constants of an expression to fit the data

    Parameters
    ----------
    simplipy_engine : SimpliPyEngine
        The expression space to use for the refiner
    '''
    input_expression: list[str]
    executable_prefix_expression: list[str]
    prefix_expression_with_constants: list[str]
    constants_symbols: list[str]
    code_string: str
    expression_code: Callable
    expression_lambda: Callable
    constants_cov: np.ndarray | None

    def __init__(self, simplipy_engine: SimpliPyEngine, n_variables: int):
        '''
        Initialize the Refiner with the expression or skeleton to be refined
        '''
        self.simplipy_engine = simplipy_engine
        self.n_variables: int = n_variables

        self.import_modules()

        self.loss = np.inf
        self.valid_fit: bool = False

        self._all_constants_values: list[tuple[np.ndarray, np.ndarray, float]] = []

    @property
    def all_constants_values(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Public, read-only view of every fit attempt as ``(constants, covariance, loss)`` tuples,
        best (lowest loss) first. Consumers (e.g. srbf baselines) read this instead of the private
        ``_all_constants_values`` so the storage can change without breaking them."""
        return self._all_constants_values

    def import_modules(self) -> None:
        '''
        Import the modules required for the expression
        '''
        # NOTE: Verified redundant for eval-name resolution and kept only as a defensive no-op.
        # simplipy's code_to_lambda binds compiled expressions to simplipy.engine's module
        # globals (FunctionType(code, globals()) inside engine.py), not to this module's
        # globals(); and SimpliPyEngine.__init__ already imports self.modules into that
        # namespace via its own import_modules(). Injecting them here therefore does not
        # affect the lambdas. Removal candidate (gate behind refine/determinism tests).
        for module in self.simplipy_engine.modules:
            if module not in globals():
                globals()[module] = importlib.import_module(module)

    def _initialize_expression(self, expression: list[str], n_inputs: int,
                               refine_scope: RefineScope = DEFAULT_REFINE_SCOPE) -> None:
        '''
        Prepare internal state for the given expression without fitting constants.

        ``refine_scope`` decides which tokens become fitted constants (see
        :func:`refinement_slots`); every other literal is compiled in verbatim.
        '''
        if not self.simplipy_engine.is_valid(expression, verbose=True):
            raise ValueError("The expression is not valid")

        self.input_expression = expression
        self.refine_scope = refine_scope
        self.slot_indices = refinement_slots(list(expression), self.simplipy_engine, refine_scope)
        # What runs: SimpliPy's realization notation, where a defined function (``sqrt``, ``logn``, ...) is written as the
        # callables of its definition (``operators_to_realizations`` alone would leave it as an unknown name).
        self.executable_prefix_expression = self.simplipy_engine.to_realization(self.input_expression)
        # Abstract exactly the scoped slots, then let simplipy's MECHANICAL helper name them
        # (its deprecated digit-only conversion is what used to free `2` in `pow x1 2`).
        abstracted = [('<constant>' if i in set(self.slot_indices) else tok) for i, tok in enumerate(self.input_expression)]
        self.prefix_expression_with_constants, self.constants_symbols = identify_constants(abstracted)
        self.code_string = self.simplipy_engine.prefix_to_infix(
            self.simplipy_engine.to_realization(self.prefix_expression_with_constants), realization=True)

        # SimpliPy's compile entry (``as_code``): it compiles each defined function as its definition, as every
        # evaluation in SimpliPy 0.15 does, so a formula written with ``sqrt`` (a ground truth as its authors wrote it)
        # is fitted like any other.
        self.expression_code = self.simplipy_engine.as_code(
            self.prefix_expression_with_constants,
            variables=[f'x{i + 1}' for i in range(n_inputs)] + self.constants_symbols
        )

        # Since the SimpliPyEngine is already initialized, we can use the same global scope
        self.expression_lambda = self.simplipy_engine.code_to_lambda(self.expression_code)

    def _assign_fits(self, fits: list[tuple[np.ndarray, np.ndarray | None, float]]) -> None:
        '''
        Consume serialized fit results and update the refiner state.
        '''
        expected_constants = len(self.constants_symbols)

        filtered: list[tuple[np.ndarray, np.ndarray, float]] = []
        for constants, cov, loss in fits:
            constants_array = np.asarray(constants, dtype=float)

            if expected_constants != len(constants_array):
                continue

            # A formula can only be written with finite numbers. A constant can end up infinite or NaN where the
            # prediction does not show it (``x1 + exp(c)`` at c = -inf is x1), so its loss alone looks valid. Such a
            # restart failed, like one with a NaN loss: it sorts last and is never a valid fit.
            if not np.all(np.isfinite(constants_array)):
                loss = np.nan

            cov_array = np.asarray(cov) if cov is not None else np.asarray([], dtype=float)
            filtered.append((constants_array, cov_array, float(loss)))

        self._all_constants_values = sorted(filtered, key=fit_sort_key)
        # valid_fit now describes INDEX 0, not "some entry somewhere": with non-finite losses
        # sunk to the back, a finite best is at index 0 whenever one exists, so every consumer
        # that reads `_all_constants_values[0]` after checking `valid_fit` gets a usable fit.
        if self._all_constants_values:
            self.loss = float(self._all_constants_values[0][-1])
        else:
            self.loss = np.inf
        self.valid_fit = bool(self._all_constants_values) and bool(np.isfinite(self.loss))

    @classmethod
    def from_serialized(
            cls,
            simplipy_engine: SimpliPyEngine,
            n_variables: int,
            expression: list[str],
            n_inputs: int,
            fits: list[tuple[np.ndarray, np.ndarray | None, float]],
            refine_scope: RefineScope = DEFAULT_REFINE_SCOPE) -> 'Refiner':
        '''
        Reconstruct a Refiner from cached fit results (``refine_scope`` must match the fit's).
        '''
        refiner = cls(simplipy_engine=simplipy_engine, n_variables=n_variables)
        refiner._initialize_expression(expression, n_inputs, refine_scope)
        refiner._assign_fits(fits)
        return refiner

    def fit(
            self,
            expression: list[str],
            X: np.ndarray,
            y: np.ndarray,
            p0: np.ndarray | None = None,
            p0_noise: Literal['uniform', 'normal', 'cauchy', 'magspan'] | None = 'normal',
            p0_noise_kwargs: dict | None = None,
            n_restarts: int = 8,
            method: Literal[
                'curve_fit_lm',
                'minimize_bfgs',
                'minimize_lbfgsb',
                'minimize_neldermead',
                'minimize_powell',
                'least_squares_trf',
                'least_squares_dogbox',
            ] = 'curve_fit_lm',
            no_constants_error: Literal['raise', 'ignore'] = 'ignore',
            optimizer_kwargs: dict | None = None,
            converge_error: Literal['raise', 'ignore'] = 'ignore',
            refine_scope: RefineScope = DEFAULT_REFINE_SCOPE,
            y_bars: Any = None) -> 'Refiner':
        '''
        Fit the constants of the expression to the data

        Parameters
        ----------
        expression : list
            The expression to fit in prefix notation
        X : np.ndarray
            The input data
        y : np.ndarray
            The output data
        p0 : np.ndarray, optional
            Initial guess for the constants
        p0_noise : str, optional
            Add noise to the initial guess. One of
            - 'uniform': Uniform noise
            - 'normal': Normal noise
            - 'cauchy': Heavy-tailed Cauchy noise (matches a cauchy training prior over constants)
            - 'magspan': Magnitude-spanning init, random sign * 10**U(log_low, log_high)
        p0_noise_kwargs : dict, optional
            Keyword arguments for the noise generation
        n_restarts : int, optional
            Number of restarts for the optimization
        method : str, optional
            The optimization method to use. One of
            - 'curve_fit_lm': Use the curve_fit method with the Levenberg-Marquardt algorithm
            - 'minimize_bfgs': Use the minimize method with the BFGS algorithm
            - 'minimize_lbfgsb': Use the minimize method with the L-BFGS-B algorithm
            - 'minimize_neldermead': Use the minimize method with the Nelder-Mead algorithm
            - 'minimize_powell': Use the minimize method with the Powell algorithm
            - 'least_squares_trf': Use the least_squares solver with the trust region reflective algorithm
            - 'least_squares_dogbox': Use the least_squares solver with the dogbox algorithm
        no_constants_error : str, optional
            What to do if the expression does not contain any constants. One of
            - 'raise': Raise an error
            - 'ignore': Ignore the error
        optimizer_kwargs : dict, optional
            Keyword arguments for the optimizer
        converge_error : str, optional
            What to do if the optimization does not converge. One of
            - 'raise': Raise an error
            - 'ignore': Ignore the error
        refine_scope : {'placeholders', 'fittable', 'all'}, optional
            Which literals are fitted (see :func:`refinement_slots`). ``'fittable'`` (default):
            every placeholder plus every spelled literal a constant optimizer can move; typed
            literals (pow exponents, rootn indices) stay verbatim. ``'placeholders'``: only the
            placeholder slots. ``'all'``: every literal, typed ones included.
        y_bars : float or np.ndarray, optional
            Error bars of y for a weighted fit: a scalar, a per-point ``(n,)`` bar or an ``(n, 2)`` array of
            ``[lower, upper]`` per point (:func:`as_y_bars`). Each residual is divided by the bar on its side
            (:func:`y_sigma`: the upper bar where the model lies above the point, the lower bar elsewhere, the other
            side where that one is zero or missing), so the constants minimize chi2, and every fit's loss is chi2
            over the fitted rows divided by their count. Per method: ``curve_fit_lm`` runs MINPACK's
            Levenberg-Marquardt (``scipy.optimize.leastsq``, the routine ``curve_fit`` runs) on the normalized
            residual, ``least_squares_*`` take the normalized residual as their residual and ``minimize_*`` minimize
            its mean square. One bar for every row (a scalar) only scales chi2: the optimizer then runs on the plain
            residual, so the constants are exactly those of a fit without bars, and the loss is still chi2 per row.
            Raises ValueError when a row with a finite y has no usable bar on either side.
            ``None`` (default): unweighted least squares, the loss is the mean squared residual.

        Returns
        -------
        Refiner
            The refiner object
        '''
        # Accept a 1-D y (n,) as well as (n, 1): the fit code indexes y[:, 0], so coerce to 2-D here
        # (matches FlashANSR.fit, which accepts 1-D targets) instead of raising an opaque IndexError.
        y = np.asarray(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        # Weighted least squares: the per-row sigma of each residual sign, (n, 2); None fits unweighted.
        sigma = None if y_bars is None else y_sigma(y_bars, y)
        # One sigma for every fitted row (uniform_sigma): the losses below are the plain ones, so the restarts are
        # compared and ranked exactly as in an unweighted fit, and they are put on the chi2 scale (over sigma**2)
        # only once ranked. Dividing first could round two nearly equal losses into a tie and pick another restart.
        one_sigma = None
        if sigma is not None:
            one_sigma = uniform_sigma(sigma[np.all(np.isfinite(y), axis=-1) & np.all(np.isfinite(np.asarray(X)), axis=-1)])
        loss_sigma = None if one_sigma is not None else sigma
        self._initialize_expression(expression, X.shape[1], refine_scope)

        def pred_function(X: np.ndarray, *constants: np.ndarray | None) -> np.ndarray:
            if len(constants) == 0:
                y_pred = self.expression_lambda(*X.T)
            else:
                y_pred = self.expression_lambda(*X.T, *constants)

            n_samples = X.shape[0]

            if isinstance(y_pred, torch.Tensor):
                y_pred = y_pred.detach().cpu().numpy()

            if isinstance(y_pred, np.ndarray):
                if y_pred.ndim == 0:
                    y_pred = np.full((n_samples,), float(y_pred))
                else:
                    y_pred = y_pred.reshape(-1)
                    if y_pred.size == 1 and n_samples > 1:
                        y_pred = np.full((n_samples,), float(y_pred[0]))
                    elif y_pred.size != n_samples:
                        y_pred = np.resize(y_pred, n_samples)
            else:
                y_pred = np.full((n_samples,), y_pred)

            return np.asarray(y_pred, dtype=float)

        # Forget all previous results
        self._all_constants_values = []
        constants_values = None
        constants_cov = None

        if len(self.constants_symbols) == 0:
            if no_constants_error == 'raise':
                raise ValueError("The expression does not contain any constants")

            constants_values = np.array([])
            constants_cov = np.array([])
            # R1: score on the rows inside the contract's domain (finite X and y) -- the same mask
            # the optimizer fits under. Identical on finite data; a nonfinite row is outside R^n
            # and may neither fit nor convict a fit.
            _r1 = np.all(np.isfinite(y), axis=-1) & np.all(np.isfinite(X), axis=-1)
            try:
                diff = pred_function(X[_r1]) - y[_r1, 0]
                if loss_sigma is not None:
                    diff = weighted_residual(diff, loss_sigma[_r1])
                if np.isnan(diff).any():
                    self.loss = np.nan
                else:
                    self.loss = np.mean(diff ** 2)  # type: ignore
            except OverflowError:
                self.loss = np.nan
            if one_sigma is not None:
                self.loss = self.loss / one_sigma ** 2

            self._all_constants_values.append((constants_values, constants_cov, self.loss))  # type: ignore
            # A constant-free candidate IS a completed fit: judge it by its loss. This
            # early return used to leave valid_fit at its __init__ False, so every
            # zero-constant beam was silently discarded by the refinement workers.
            # Beams that carry constants mask the bug; tagged emissions surface it as
            # whole-problem ConvergenceErrors.
            self.valid_fit = bool(np.isfinite(self.loss))

            return self

        self._all_constants_values = []
        self.valid_fit = False
        _r1 = np.all(np.isfinite(y), axis=-1) & np.all(np.isfinite(X), axis=-1)

        for _ in range(n_restarts):
            try:
                constants, constants_cov = self._fit(pred_function, X, y, p0, p0_noise, p0_noise_kwargs, method, no_constants_error, optimizer_kwargs,
                                                     sigma=sigma)
            except (ConvergenceError, OverflowError):
                self._all_constants_values.append((np.array([]), np.array([]), np.nan))
                continue

            try:
                diff = pred_function(X[_r1], *constants) - y[_r1, 0]
                if loss_sigma is not None:
                    diff = weighted_residual(diff, loss_sigma[_r1])
                if np.isnan(diff).any():
                    loss = np.nan
                else:
                    loss = np.mean(diff ** 2)  # type: ignore
            except (OverflowError, TypeError):
                loss = np.nan

            self._all_constants_values.append((constants, constants_cov, loss))

        expected_constants = len(self.constants_symbols)
        filtered_constants: list[tuple[np.ndarray, np.ndarray | None, float]] = []
        for constants, constants_cov, loss in self._all_constants_values:
            if len(constants) == expected_constants:
                filtered_constants.append((constants, constants_cov, loss))

        self._assign_fits(filtered_constants)
        if one_sigma is not None:
            # ranked on the plain losses above; now chi2 per row, in the same order (division keeps it)
            self._all_constants_values = [(constants, constants_cov, loss / one_sigma ** 2)
                                          for constants, constants_cov, loss in self._all_constants_values]
            self.loss = self.loss / one_sigma ** 2

        if not self.valid_fit and converge_error == 'raise':
            raise ConvergenceError(f"The optimization did not converge after {n_restarts} restarts")

        return self

    def _fit(
            self,
            pred_function: Callable,
            X: np.ndarray,
            y: np.ndarray,
            p0: np.ndarray | None = None,
            p0_noise: Literal['uniform', 'normal', 'cauchy', 'magspan'] | None = 'normal',
            p0_noise_kwargs: dict | None = None,
            method: Literal[
                'curve_fit_lm',
                'minimize_bfgs',
                'minimize_lbfgsb',
                'minimize_neldermead',
                'minimize_powell',
                'least_squares_trf',
                'least_squares_dogbox',
            ] = 'curve_fit_lm',
            no_constants_error: Literal['raise', 'ignore'] = 'ignore',
            optimizer_kwargs: dict | None = None,
            sigma: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        '''
        Fit the constants of the expression to the data

        Parameters
        ----------
        pred_function : Callable
            Function that predicts y from X and the constants
        X : np.ndarray
            The input data
        y : np.ndarray
            The output data
        p0 : np.ndarray, optional
            Initial guess for the constants
        p0_noise : str, optional
            Add noise to the initial guess. One of
            - 'uniform': Uniform noise
            - 'normal': Normal noise
            - 'cauchy': Heavy-tailed Cauchy noise (matches a cauchy training prior over constants)
            - 'magspan': Magnitude-spanning init, random sign * 10**U(log_low, log_high)
        p0_noise_kwargs : dict, optional
            Keyword arguments for the noise generation
        method : str, optional
            The optimization method to use. One of
            - 'curve_fit_lm': Use the curve_fit method with the Levenberg-Marquardt algorithm
            - 'minimize_bfgs': Use the minimize method with the BFGS algorithm
            - 'minimize_lbfgsb': Use the minimize method with the L-BFGS-B algorithm
            - 'minimize_neldermead': Use the minimize method with the Nelder-Mead algorithm
            - 'minimize_powell': Use the minimize method with the Powell algorithm
            - 'least_squares_trf': Use the least_squares solver with the trust region reflective algorithm
            - 'least_squares_dogbox': Use the least_squares solver with the dogbox algorithm
        no_constants_error : str, optional
            What to do if the expression does not contain any constants. One of
            - 'raise': Raise an error
            - 'ignore': Ignore the error
        optimizer_kwargs : dict, optional
            Keyword arguments for the optimizer
        sigma : np.ndarray, optional
            :func:`y_sigma`'s ``(n, 2)`` per-row sigma: fit the normalized residual (:func:`weighted_residual`)
            instead of the plain one. One sigma for every fitted row only scales the objective, so the fit then
            runs the unweighted optimizer path and only the covariance is put on the weighted scale. ``None``:
            unweighted.
        '''

        if len(self.constants_symbols) == 0:
            if no_constants_error == 'raise':
                raise ValueError("The expression does not contain any constants")
            return np.array([]), np.array([])

        p0_noise_kwargs = p0_noise_kwargs or {}
        optimizer_kwargs = optimizer_kwargs or {}

        # Copy p0 so per-restart noise is never accumulated in place across restarts, and the
        # caller-supplied array is never mutated (each restart starts from a fresh initial guess).
        p0 = np.zeros(len(self.constants_symbols)) if p0 is None else np.array(p0, dtype=float)

        # Initial guess for the constants
        if isinstance(p0_noise, str):
            match p0_noise:
                case 'uniform':
                    match p0_noise_kwargs.get('type', 'add'):
                        case 'add':
                            p0 += np.random.uniform(size=len(self.constants_symbols), low=p0_noise_kwargs.get('low', 0), high=p0_noise_kwargs.get('high', 1))
                        case 'multiply':
                            p0 *= np.random.uniform(size=len(self.constants_symbols), low=p0_noise_kwargs.get('low', 0), high=p0_noise_kwargs.get('high', 1))
                        case _:
                            raise ValueError(f"Invalid option for p0_noise: Expected one of 'add', 'multiply', got {p0_noise_kwargs.get('type', 'add')}")
                case 'normal':
                    match p0_noise_kwargs.get('type', 'add'):
                        case 'add':
                            p0 += np.random.normal(size=len(self.constants_symbols), loc=p0_noise_kwargs.get('loc', 0), scale=p0_noise_kwargs.get('scale', 1))
                        case 'multiply':
                            p0 *= np.random.normal(size=len(self.constants_symbols), loc=p0_noise_kwargs.get('loc', 0), scale=p0_noise_kwargs.get('scale', 1))
                        case _:
                            raise ValueError(f"Invalid option for p0_noise: Expected one of 'add', 'multiply', got {p0_noise_kwargs.get('type', 'add')}")
                case 'cauchy':
                    # Heavy-tailed init matching a cauchy training prior over constants. standard_cauchy is
                    # location 0 / scale 1; rescale + shift to (loc, scale). Cauchy has no finite moments, so
                    # individual draws can be very large -- intended only for matching a cauchy training prior.
                    cauchy_draw = np.random.standard_cauchy(size=len(self.constants_symbols)) * p0_noise_kwargs.get('scale', 1) + p0_noise_kwargs.get('loc', 0)
                    match p0_noise_kwargs.get('type', 'add'):
                        case 'add':
                            p0 += cauchy_draw
                        case 'multiply':
                            p0 *= cauchy_draw
                        case _:
                            raise ValueError(f"Invalid option for p0_noise: Expected one of 'add', 'multiply', got {p0_noise_kwargs.get('type', 'add')}")
                case 'magspan':
                    # Magnitude-spanning init: random sign * 10**U(log_low, log_high), so each restart's
                    # p0 lands at a log-uniformly-drawn magnitude rather than clustering near one scale.
                    # Defaults |p0| in [10**-0.5, 10**3] ~= [0.32, 1000], the band screened synthetically
                    # against cauchy/normal. Independent of `scale`; tune the span via log_low/log_high.
                    k = len(self.constants_symbols)
                    magspan_draw = np.random.choice([-1.0, 1.0], size=k) * 10.0 ** np.random.uniform(
                        low=p0_noise_kwargs.get('log_low', -0.5), high=p0_noise_kwargs.get('log_high', 3.0), size=k)
                    match p0_noise_kwargs.get('type', 'add'):
                        case 'add':
                            p0 += magspan_draw
                        case 'multiply':
                            p0 *= magspan_draw
                        case _:
                            raise ValueError(f"Invalid option for p0_noise: Expected one of 'add', 'multiply', got {p0_noise_kwargs.get('type', 'add')}")
                case None:
                    pass
                case _:
                    raise ValueError(f"Invalid option for p0: Expected one of 'uniform', 'normal', 'cauchy', 'magspan' or None, got {p0}")

        # Minimize the objective function
        try:
            # R1 (SIMPLIFICATION_CONTRACT_v2 §3): variables range over R -- nan is never an INPUT.
            # Masking on y alone left X unvalidated (the contract's named unmet obligation): a
            # nonfinite X row is a row outside the domain the rules are certified on, and it must
            # be excluded at the boundary rather than poison the fit. No-op on finite data.
            valid_mask = np.all(np.isfinite(y), axis=-1) & np.all(np.isfinite(X), axis=-1)
            X_valid = X[valid_mask]
            y_valid = y[valid_mask]
            sigma_valid = None if sigma is None else sigma[valid_mask]
            # One sigma for every row (a scalar error bar) scales the objective by 1 / sigma**2 and moves no optimum.
            # The fit then takes the unweighted optimizer path, so its constants are bit for bit those of a fit
            # without bars (the ranking prices the realized constants down to their last bits), and only the
            # covariance is put on the weighted scale after the fit.
            one_sigma = uniform_sigma(sigma_valid)
            if one_sigma is not None:
                sigma_valid = None

            # Ignore OptimizeWarning warnings
            warnings.filterwarnings("ignore", category=OptimizeWarning)

            if sigma_valid is None:
                def objective(p: np.ndarray) -> float:
                    return np.mean((pred_function(X_valid, *p) - y_valid.flatten()) ** 2)

                def residuals(p: np.ndarray) -> np.ndarray:
                    return pred_function(X_valid, *p) - y_valid.flatten()
            else:
                # Weighted: the residual normalized by the bar on its side, the same quantity for every method.
                y_flat = y_valid.flatten()

                def residuals(p: np.ndarray) -> np.ndarray:
                    return weighted_residual(pred_function(X_valid, *p) - y_flat, sigma_valid)

                def objective(p: np.ndarray) -> float:
                    return np.mean(residuals(p) ** 2)

            def _safe_matrix(mat: Any) -> np.ndarray:
                if mat is None:
                    return np.asarray([])
                if hasattr(mat, 'todense'):
                    return np.asarray(mat.todense())
                try:
                    return np.asarray(mat)
                except Exception:
                    return np.asarray([])

            match method:
                case 'curve_fit_lm' if sigma_valid is not None or one_sigma is not None:
                    # MINPACK on the residual itself: the routine and iterates curve_fit runs, with the covariance
                    # unscaled by the residual variance (rescaled to absolute below under one sigma)
                    popt, pcov = _levenberg_marquardt(residuals, p0, optimizer_kwargs)
                case 'curve_fit_lm':
                    popt, pcov = curve_fit(pred_function, X_valid, y_valid.flatten(), p0, **optimizer_kwargs)
                case 'minimize_bfgs':
                    res = minimize(objective, p0, method='BFGS', **optimizer_kwargs)
                    popt = res.x
                    pcov = _safe_matrix(getattr(res, 'hess_inv', None))
                case 'minimize_lbfgsb':
                    res = minimize(objective, p0, method='L-BFGS-B', **optimizer_kwargs)
                    popt = res.x
                    pcov = _safe_matrix(getattr(res, 'hess_inv', None))
                case 'minimize_neldermead':
                    res = minimize(objective, p0, method='Nelder-Mead', **optimizer_kwargs)
                    popt = res.x
                    pcov = np.asarray([])
                case 'minimize_powell':
                    res = minimize(objective, p0, method='Powell', **optimizer_kwargs)
                    popt = res.x
                    pcov = np.asarray([])
                case 'least_squares_trf':
                    res = least_squares(residuals, p0, method='trf', **optimizer_kwargs)
                    popt = res.x
                    pcov = _safe_matrix(getattr(res, 'jac', None))
                case 'least_squares_dogbox':
                    res = least_squares(residuals, p0, method='dogbox', **optimizer_kwargs)
                    popt = res.x
                    pcov = _safe_matrix(getattr(res, 'jac', None))
                case _:
                    raise ValueError(f"Unknown optimization method: {method}")

            if one_sigma is not None:
                # what the normalized residual would have given: its Jacobian is the plain one over sigma (the
                # matrix least_squares_* keep), its inverse curvature (curve_fit_lm, minimize_*) times sigma**2
                pcov = np.asarray(pcov) / one_sigma if method.startswith('least_squares') else np.asarray(pcov) * one_sigma ** 2

        except (RuntimeError, TypeError, ValueError) as exc:
            raise ConvergenceError("The optimization did not converge") from exc

        return popt, pcov

    def predict(self, X: np.ndarray | torch.Tensor, nth_best_constants: int = 0) -> np.ndarray:
        '''
        Predict the output of the expression with the fitted constants

        Parameters
        ----------
        X : np.ndarray or torch.Tensor
            The input data
        nth_best_constants : int, optional
            An index specifying which fitted constants to use. By default 0 (the best constants)

        Returns
        -------
        np.ndarray
            The predicted output
        '''
        constants_values = self._all_constants_values[nth_best_constants][0]

        if len(constants_values) != len(self.constants_symbols):
            return np.full((X.shape[0], 1), np.nan)

        X = pad_input_set(X, self.n_variables)

        if len(self.constants_symbols) == 0 or len(constants_values) == 0:
            y = self.expression_lambda(*X.T)
        else:
            y = self.expression_lambda(*X.T, *constants_values)  # type: ignore

        if not isinstance(y, (np.ndarray, torch.Tensor)):
            if isinstance(X, torch.Tensor):
                y = torch.full((X.shape[0], 1), y)
            else:
                y = np.full((X.shape[0], 1), y)

        if len(y) == 1:
            # Repeat y to match the shape of x
            if isinstance(X, torch.Tensor):
                y = torch.repeat_interleave(y, X.shape[0], dim=0)
            else:
                y = np.repeat(y, X.shape[0])

        return y.reshape(-1, 1)

    def transform(self, expression: list[str], nth_best_constants: int = 0, return_prefix: bool = False, precision: int | None = None, variable_mapping: dict | None = None, **kwargs: Any) -> list[str] | str:
        '''
        Insert the fitted constants to the expression

        Parameters
        ----------
        expression : list
            The expression to transform
        nth_best_constants : int, optional
            An index specifying which fitted constants to use. By default 0 (the best constants)
        return_prefix : bool, optional
            Whether to return the expression in prefix notation. By default False
        precision : int or None, optional
            Decimal places to round the substituted constants to, for DISPLAY. By default None,
            which substitutes the round-trip-exact ``repr`` of each value and loses nothing.
            The former default of 2 silently published the ZERO FUNCTION for any |c| < 0.005:
            fitting ``6.674e-11 * x1 * x2`` produced ``'0.0 * (x1 * x2)'`` while the reported fvu
            was ~0 and ``Candidate.constants`` held the true value. FastSRB constants span
            |c| ~ 1e-30 .. 1e+8, so that is the common case, not a corner.
        variable_mapping : dict, optional
            A dictionary mapping the variables to their names. By default None (use the default variable names)

        Returns
        -------
        list[str] or str
            The transformed expression
        '''
        constants_values = np.asarray(self._all_constants_values[nth_best_constants][0], dtype=float)

        expression_tokens = list(expression)
        if constants_values.size:
            if precision is None:
                # repr() of a float round-trips exactly; str() would too on py3, but repr states the
                # intent (no information is dropped between the fit and the published expression).
                substituted = [repr(float(v)) for v in constants_values.tolist()]
            else:
                substituted = [str(v) for v in np.round(constants_values, precision).tolist()]
            constant_iter = iter(substituted)

            # Walk the SAME token list the fit was built from, position by position, instead of
            # re-deciding here what a constant site looks like. identify_constants(
            # convert_numbers_to_constant=True) turns plain numeric LITERALS into fitted degrees of
            # freedom too, and the old test ('<constant>' / 'C_*' / in constants_symbols) did not
            # recognise them: on ['+','*','2','x1','<constant>'] fitted to 7*x1 + 100 it skipped the
            # '2', wrote C_0's value into C_1's slot and dropped the rest at the StopIteration --
            # publishing 2*x1 + 7.0 for a function that had fitted EXACTLY as 7*x1 + 100.
            fitted_sites = getattr(self, 'prefix_expression_with_constants', None) or []
            if len(fitted_sites) == len(expression_tokens):
                site_iter: Iterable[tuple[int, str]] = zip(range(len(expression_tokens)), fitted_sites)
            else:
                # The caller passed a different expression than the one that was fitted (a legal use
                # of transform). Fall back to the token test, which is right whenever no numeric
                # literal was silently promoted to a constant.
                site_iter = ((idx, token) for idx, token in enumerate(expression_tokens))

            n_substituted = 0
            for idx, site_token in site_iter:
                is_constant_site = (
                    site_token == "<constant>"
                    or site_token.startswith("C_")
                    or site_token in self.constants_symbols
                )
                if not is_constant_site:
                    continue

                try:
                    value = next(constant_iter)
                except StopIteration:
                    # Fewer fitted values than sites: leave the remaining slots as the literal
                    # '<constant>' placeholder. That IS the explicit marker -- an expression still
                    # carrying '<constant>' cannot be mistaken for a finished one, so there is
                    # nothing plausible-looking to guard against here. The defect this block fixes
                    # was misALIGNMENT (a value written into the wrong slot), not truncation.
                    break

                expression_tokens[idx] = value
                n_substituted += 1

        expression_with_values = expression_tokens

        if variable_mapping is not None:
            expression_with_values = apply_variable_mapping(expression_with_values, variable_mapping)

        if return_prefix:
            return expression_with_values

        expression_with_values_infix = self.simplipy_engine.prefix_to_infix(expression_with_values, **kwargs)
        return expression_with_values_infix

    def __str__(self) -> str:
        '''
        Return the string representation of the Refiner

        Returns
        -------
        str
            The string representation
        '''
        return f"Refiner(expression={self.input_expression}, best_constants={self._all_constants_values[0][0]}, best_loss={self._all_constants_values[0][2]})"
