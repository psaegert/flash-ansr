"""Error bars of y weight the constant fit and the ranking (``fit(y_err=)``, ``RefineConfig.error_weights``).

Each residual is divided by the bar on its side (the upper bar where the candidate lies above the point, the lower bar
where it lies below, the other side where that one is zero or missing). The constants minimize chi2 on every
refinement path, the ranking's fit term is the weighted FVU, and every candidate reports chi2 and ndf. Without bars, or
with ``error_weights='off'``, nothing changes.

The candidates are fixed expressions (the oracle's ground truth, several of them where a ranking is compared), fitted
through the unchanged pipeline on a model with random weights that is never consulted for them.
"""
import numpy as np
import pytest
import torch
from scipy.optimize import curve_fit, least_squares
from simplipy import SimpliPyEngine

from flash_ansr import FlashANSR, OracleConfig, RefineConfig
from flash_ansr.inference import FitResult
from flash_ansr.model.flash_ansr_model import FlashANSRModel
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.oracle import oracle_beams
from flash_ansr.refine import Refiner, weighted_residual, weighted_variance, y_sigma
from flash_ansr.scoring import FLOAT64_EPS, order_rows, ranking_fvu, resolve_ranking, two_part_strength
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.paths import get_path

LINE = ["+", "3.0", "*", "2.0", "x1"]              # c0 + c1 * x1
PROPORTIONAL = ["*", "2.0", "x1"]                   # c * x1
EXPONENTIAL = ["*", "2.0", "exp", "*", "0.5", "x1"]  # c0 * exp(c1 * x1)
GROWTH = ["*", "2.0", "exp", "x1"]                  # c * exp(x1)
PLANE = ["+", "*", "2.0", "x1", "*", "0.5", "x2"]   # c0 * x1 + c1 * x2


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("base", install=True)


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))


def _model(missing_values: bool = False) -> FlashANSRModel:
    """The suite's test model, built to read error bars (random weights: never used for the candidates)."""
    config = load_config(get_path("configs", "test", "model.yaml"))
    config["encoder_error_bars"] = True
    if missing_values:   # an encoder that reads a missing value as zero bits, trained with missing values
        config["encoder_absent_inputs"] = "zero"
        config["trained_with_missing_values"] = True
    torch.manual_seed(0)
    return FlashANSRModel.from_config(config).eval()


@pytest.fixture(scope="module")
def model() -> FlashANSRModel:
    return _model()


def _estimator(engine, tokenizer, model, laws, *, workers=0, **refine) -> FlashANSR:  # type: ignore[no-untyped-def]
    """An estimator whose candidates are exactly ``laws`` (the oracle's serialization of each, one beam per law)."""
    refine = {"n_restarts": 4, "constant_ladder": False, "typed_spans": "freeze", **refine}
    nsr = FlashANSR(simplipy_engine=engine, flash_ansr_model=model, tokenizer=tokenizer,
                    generation_config=OracleConfig(expression=laws[0]), refine=refine,
                    compute={"workers": workers}, model_directory=None)
    drawn = [oracle_beams(law, engine=engine, tokenizer=tokenizer) for law in laws]
    assert all(len(d[0]) == 1 for d in drawn), "every law must be a candidate"

    def sample(*args, **kwargs):  # type: ignore[no-untyped-def]
        return tuple([item for d in drawn for item in d[k]] for k in range(4))

    nsr._sample = sample  # type: ignore[method-assign]
    return nsr


def _counts(n: int = 41, seed: int = 0):  # type: ignore[no-untyped-def]
    """Binned counts falling from ~8000 to ~100 with Poisson bars: a heteroscedastic straight line."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, n)
    y = rng.poisson(8000.0 - 790.0 * x).astype(float)
    return x.reshape(-1, 1), y, np.sqrt(y)


def _decay(seed: int = 1):  # type: ignore[no-untyped-def]
    """Binned counts of an exponential decay from ~80k down to ~3k, with Poisson bars."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, 30)
    y = rng.poisson(80000.0 * np.exp(-0.33 * x)).astype(float)
    return x.reshape(-1, 1), y, np.sqrt(y)


def _snapshot(result: FitResult) -> list[tuple]:
    return [(tuple(c.expression), tuple(c.constants), c.score, c.fvu, c.mdl, c.wfvu, c.wfvu_all, c.chi2, c.ndf)
            for c in result.candidates]


def _check_weighted_numbers(result: FitResult, X: np.ndarray, y: np.ndarray, bars: np.ndarray) -> None:
    """Every candidate's chi2, ndf, wfvu and score, recomputed from its own constants and the sign-chosen sigma."""
    sigma = y_sigma(bars, y)
    n_points = int(np.isfinite(y).sum())
    all_variance = weighted_variance(y, sigma)
    weight = two_part_strength(n_points)
    assert result.candidates, "vacuous: nothing fitted"
    for rank, c in enumerate(result.candidates):
        f = np.asarray(result.predict(X, rank), dtype=float).reshape(-1)
        rows = np.isfinite(f) & np.isfinite(y)
        r = weighted_residual(f[rows] - y[rows], sigma[rows])
        chi2 = float(np.sum(r ** 2))
        assert c.chi2 == pytest.approx(chi2, rel=1e-9, abs=1e-12)
        assert c.n_rows == int(rows.sum())
        assert c.ndf == int(rows.sum()) - len(c.constants)
        assert c.chi2_ndf == pytest.approx(chi2 / c.ndf, rel=1e-9) if c.ndf > 0 else np.isnan(c.chi2_ndf)
        assert c.wfvu == pytest.approx((chi2 / rows.sum()) / weighted_variance(y[rows], sigma[rows]), rel=1e-9, abs=1e-15)
        assert c.wfvu_all == pytest.approx((chi2 / rows.sum()) / all_variance, rel=1e-9, abs=1e-15)
        expected = c.coverage * np.log10(max(c.wfvu_all, FLOAT64_EPS)) + weight * c.mdl / 1000.0
        assert c.score == pytest.approx(expected, rel=1e-9, abs=1e-9)
        unweighted = float(np.mean((f[rows] - y[rows]) ** 2) / np.var(y[rows]))
        assert c.fvu == pytest.approx(unweighted, rel=1e-9, abs=1e-15), "fvu stays the unweighted FVU"


# --- the sign-chosen sigma ----------------------------------------------------------------------------------------

def test_the_side_follows_the_residual_and_falls_back_to_the_other_bar():
    y = np.array([0.0, 5.0, 5.0, 5.0])
    bars = np.array([[0.0, 1.84],        # an empty bin of a Poisson histogram (Garwood bars)
                     [np.nan, 2.0],      # no lower bar
                     [1.0, 3.0],         # asymmetric
                     [4.0, np.nan]])     # no upper bar
    sigma = y_sigma(bars, y)
    np.testing.assert_array_equal(sigma, [[1.84, 1.84], [2.0, 2.0], [1.0, 3.0], [4.0, 4.0]])
    below, above = -0.5, 0.5             # f - y: the model under the point, and over it
    np.testing.assert_allclose(weighted_residual(np.full(4, below), sigma), below / np.array([1.84, 2.0, 1.0, 4.0]))
    np.testing.assert_allclose(weighted_residual(np.full(4, above), sigma), above / np.array([1.84, 2.0, 3.0, 4.0]))
    assert weighted_residual(np.zeros(4), sigma).tolist() == [0.0] * 4, "continuous at f = y"


@pytest.mark.parametrize("bad", [(0.0, 0.0), (np.nan, np.nan), (0.0, np.nan)])
def test_a_row_without_a_usable_bar_on_either_side_is_refused(bad):
    y = np.array([1.0, 2.0, 3.0])
    bars = np.array([[1.0, 1.0], bad, bad])
    with pytest.raises(ValueError, match="2 row") as error:
        y_sigma(bars, y)
    assert "error_weights='off'" in str(error.value)


def test_a_row_without_a_finite_y_needs_no_bar_and_a_negative_bar_is_refused():
    sigma = y_sigma(np.array([[1.0, 1.0], [np.nan, np.nan]]), np.array([1.0, np.nan]))
    assert np.isnan(sigma[1]).all()
    with pytest.raises(ValueError, match="non-negative"):
        y_sigma(np.array([[1.0, -1.0]]), np.array([1.0]))


def test_the_weighted_variance_uses_the_mean_of_the_usable_sides():
    y = np.array([1.0, 2.0, 4.0, 8.0])
    bars = np.array([[1.0, 3.0], [0.0, 2.0], [2.0, 2.0], [np.nan, 4.0]])
    s = np.array([2.0, 2.0, 2.0, 4.0])
    w = 1.0 / s ** 2
    mean = np.sum(w * y) / np.sum(w)
    assert weighted_variance(y, y_sigma(bars, y)) == pytest.approx(np.mean(((y - mean) / s) ** 2), rel=1e-14)
    assert weighted_variance(y, y_sigma(3.0, y)) == pytest.approx(np.var(y) / 9.0, rel=1e-14), "one bar: var(y) / bar^2"


# --- the refiner ----------------------------------------------------------------------------------------------------

def _curved(seed: int = 4):  # type: ignore[no-untyped-def]
    """A curved target with bars growing from 0.1 to 20: a straight line fitted to it lands far from the unweighted
    line when the precise left end dominates."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, 41)
    s = 0.1 + x ** 2 / 5.0
    y = 3.0 + 2.0 * x + 0.5 * x ** 2 + s * rng.standard_normal(x.size)
    return x.reshape(-1, 1), y, s


@pytest.mark.parametrize("method, rtol", [("curve_fit_lm", 1e-8), ("least_squares_trf", 1e-8),
                                          ("least_squares_dogbox", 1e-8), ("minimize_bfgs", 1e-4)])
def test_the_refiner_fits_weighted_least_squares(engine, method, rtol):
    X, y, s = _curved()
    np.random.seed(0)
    refiner = Refiner(simplipy_engine=engine, n_variables=1).fit(
        ["+", "<constant>", "*", "<constant>", "x1"], X, y, method=method, n_restarts=4, y_bars=s)
    slope, intercept = np.polyfit(X[:, 0], y, 1, w=1.0 / s)
    np.testing.assert_allclose(refiner.all_constants_values[0][0], [intercept, slope], rtol=rtol)
    plain_slope, plain_intercept = np.polyfit(X[:, 0], y, 1)
    assert not np.allclose([plain_intercept, plain_slope], [intercept, slope], rtol=10 * rtol), \
        "vacuous: weighting must move the fit by more than the tolerance"
    chi2 = np.sum(((intercept + slope * X[:, 0] - y) / s) ** 2)
    assert refiner.loss == pytest.approx(chi2 / y.size, rel=max(rtol, 1e-10)), "the loss is chi2 per row"


@pytest.mark.parametrize("method", ["curve_fit_lm", "least_squares_trf"])
def test_asymmetric_bars_fit_the_sign_dependent_residual(engine, method):
    X, y, s = _counts(seed=3)
    lower, upper = 0.5 * s, 2.0 * s
    bars = np.stack([lower, upper], axis=1)

    def residual(p):  # type: ignore[no-untyped-def]
        diff = p[0] + p[1] * X[:, 0] - y
        return diff / np.where(diff > 0, upper, lower)

    start = np.polyfit(X[:, 0], y, 1)[::-1]
    reference = least_squares(residual, start, method="trf", x_scale="jac", ftol=1e-15, xtol=1e-15, gtol=1e-15).x
    np.random.seed(0)
    refiner = Refiner(simplipy_engine=engine, n_variables=1).fit(
        ["+", "<constant>", "*", "<constant>", "x1"], X, y, method=method, n_restarts=4, y_bars=bars)
    np.testing.assert_allclose(refiner.all_constants_values[0][0], reference, rtol=1e-6)
    symmetric = np.polyfit(X[:, 0], y, 1, w=1.0 / s)[::-1]
    assert not np.allclose(reference, symmetric, rtol=1e-3), "vacuous: the sides must matter"
    assert refiner.loss == pytest.approx(np.mean(residual(reference) ** 2), rel=1e-8)


def test_a_constant_free_candidate_is_scored_by_its_chi2(engine):
    X, y, s = _counts()
    bars = np.stack([0.5 * s, 2.0 * s], axis=1)
    refiner = Refiner(simplipy_engine=engine, n_variables=1).fit(
        ["-", "8000", "*", "790", "x1"], X, y, refine_scope="placeholders", y_bars=bars)
    diff = 8000.0 - 790.0 * X[:, 0] - y
    assert refiner.valid_fit
    assert refiner.loss == pytest.approx(np.mean((diff / np.where(diff > 0, bars[:, 1], bars[:, 0])) ** 2), rel=1e-12)


def test_the_refiner_refuses_unusable_bars(engine):
    X, y, s = _counts()
    s = s.copy()
    s[[3, 7]] = 0.0
    with pytest.raises(ValueError, match="2 row"):
        Refiner(simplipy_engine=engine, n_variables=1).fit(["*", "<constant>", "x1"], X, y, y_bars=s)


# --- the estimator: constants ---------------------------------------------------------------------------------------

def test_fit_with_bars_is_weighted_least_squares(engine, tokenizer, model):
    X, y, s = _counts()
    result = _estimator(engine, tokenizer, model, [LINE]).fit(X, y, seed=0, y_err=s)
    assert len(result.candidates) == 1
    slope, intercept = np.polyfit(X[:, 0], y, 1, w=1.0 / s)
    np.testing.assert_allclose(sorted(result.best.constants), sorted([intercept, slope]), rtol=1e-8)
    np.testing.assert_allclose(np.asarray(result.predict(X)).reshape(-1), intercept + slope * X[:, 0], rtol=1e-9)
    _check_weighted_numbers(result, X, y, np.stack([s, s], axis=1))


def test_fit_of_decaying_counts_matches_curve_fit_with_absolute_sigma(engine, tokenizer, model):
    X, y, s = _decay()
    result = _estimator(engine, tokenizer, model, [EXPONENTIAL], n_restarts=8).fit(X, y, seed=0, y_err=s)
    model_fn = lambda x, a, b: a * np.exp(b * x)  # noqa: E731
    (a, b), _ = curve_fit(model_fn, X[:, 0], y, p0=(80000.0, -0.33), sigma=s, absolute_sigma=True)
    (a0, b0), _ = curve_fit(model_fn, X[:, 0], y, p0=(80000.0, -0.33))
    assert abs(b - b0) > 1e-4 * abs(b), "vacuous: the high counts must dominate the unweighted fit"
    best = result.best
    assert best is not None
    np.testing.assert_allclose(sorted(best.constants), sorted([a, b]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(result.predict(X)).reshape(-1), model_fn(X[:, 0], a, b), rtol=1e-6)
    _check_weighted_numbers(result, X, y, np.stack([s, s], axis=1))


def test_asymmetric_bars_reach_the_estimator(engine, tokenizer, model):
    X, y, s = _counts(seed=3)
    lower, upper = 0.5 * s, 2.0 * s

    def residual(p):  # type: ignore[no-untyped-def]
        diff = p[0] + p[1] * X[:, 0] - y
        return diff / np.where(diff > 0, upper, lower)

    start = np.polyfit(X[:, 0], y, 1)[::-1]
    reference = least_squares(residual, start, method="trf", x_scale="jac", ftol=1e-15, xtol=1e-15, gtol=1e-15).x
    result = _estimator(engine, tokenizer, model, [LINE]).fit(X, y, seed=0, y_err=(lower, upper))
    f = np.asarray(result.predict(X)).reshape(-1)
    np.testing.assert_allclose(f, reference[0] + reference[1] * X[:, 0], rtol=1e-7)
    _check_weighted_numbers(result, X, y, np.stack([lower, upper], axis=1))


def test_an_empty_bin_with_garwood_bars_fits_and_a_missing_side_falls_back(engine, tokenizer, model):
    # counts falling linearly to zero: the last bins are empty, with Garwood bars (lower 0, upper 1.84)
    rng = np.random.default_rng(2)
    x = np.linspace(0.0, 10.5, 22)
    y = rng.poisson(np.maximum(1000.0 - 100.0 * x, 0.0)).astype(float)
    y[-2:] = 0.0
    lower, upper = np.sqrt(y), np.sqrt(y)
    empty = y == 0.0
    lower[empty], upper[empty] = 0.0, 1.84
    lower[5], upper[5] = np.nan, 2.0             # a row with only an upper bar
    X = x.reshape(-1, 1)
    result = _estimator(engine, tokenizer, model, [LINE]).fit(X, y, seed=0, y_err=(lower, upper))
    f = np.asarray(result.predict(X)).reshape(-1)
    assert f[-1] < y[-1], "vacuous: the line must pass below the last empty bin, which has no lower bar"
    # the sigma each row is divided by, written out: the empty bins' 1.84 on either side, the one-sided row's 2.0
    sigma = np.sqrt(y)
    sigma[empty] = 1.84
    sigma[5] = 2.0
    best = result.best
    assert best is not None
    assert best.chi2 == pytest.approx(np.sum(((f - y) / sigma) ** 2), rel=1e-9)
    # every row's two sides resolve to one sigma here, so the fit is weighted least squares with those sigmas
    slope, intercept = np.polyfit(x, y, 1, w=1.0 / sigma)
    np.testing.assert_allclose(f, intercept + slope * x, rtol=1e-7, atol=1e-6)
    _check_weighted_numbers(result, X, y, np.stack([lower, upper], axis=1))


# --- the estimator: what does not change ----------------------------------------------------------------------------

def test_without_bars_or_with_weights_off_nothing_changes(engine, tokenizer, model):
    X, y, s = _decay()
    laws = [EXPONENTIAL, LINE, GROWTH]
    plain = _estimator(engine, tokenizer, model, laws).fit(X, y, seed=0)
    lower, upper = s.copy(), s.copy()
    lower[0] = upper[0] = 0.0                    # unusable for a weighted fit: 'off' must not look at it
    off = _estimator(engine, tokenizer, model, laws, error_weights="off").fit(X, y, seed=0, y_err=(lower, upper))
    assert len(plain.candidates) == 3
    assert _snapshot(off) == _snapshot(plain), "bit for bit: constants, order, scores"
    for c in plain.candidates:
        assert (c.wfvu, c.wfvu_all, c.chi2, c.ndf, c.chi2_ndf) == (None, None, None, None, None)
        expected = np.log10(max(c.fvu, FLOAT64_EPS)) + two_part_strength(y.size) * c.mdl / 1000.0
        assert c.score == pytest.approx(expected, rel=1e-12), "ranked on the unweighted FVU"
    frame = plain.to_dataframe()
    assert {"wfvu", "wfvu_all", "chi2", "ndf", "chi2_ndf"} <= set(frame.columns)
    assert frame["chi2"].isna().all() and frame["chi2_ndf"].isna().all()


@pytest.mark.parametrize("ladder", [False, True])
def test_a_scalar_bar_changes_neither_the_constants_nor_the_order(engine, tokenizer, model, ladder):
    X, y, _ = _decay()
    laws = [EXPONENTIAL, LINE, GROWTH, PROPORTIONAL]
    plain = _estimator(engine, tokenizer, model, laws, constant_ladder=ladder).fit(X, y, seed=0)
    scalar = _estimator(engine, tokenizer, model, laws, constant_ladder=ladder).fit(X, y, seed=0, y_err=250.0)
    assert len(plain.candidates) >= 4
    assert [c.expression for c in scalar.candidates] == [c.expression for c in plain.candidates]
    for a, b in zip(scalar.candidates, plain.candidates):
        # bit for bit: the ranking prices the realized constants, and a price moves with their last bits
        assert a.constants == b.constants and a.mdl == b.mdl and a.spelling == b.spelling
        assert a.fvu == b.fvu
        assert a.wfvu == pytest.approx(b.fvu, rel=1e-12), "one bar for every point: the weighted FVU is the FVU"
        assert a.score == pytest.approx(b.score, rel=1e-12, abs=1e-12)
        assert a.chi2 == pytest.approx(b.fvu * np.var(y) * y.size / 250.0 ** 2, rel=1e-9)


@pytest.mark.parametrize("method", ["curve_fit_lm", "least_squares_trf", "minimize_bfgs", "minimize_neldermead"])
def test_the_refiner_under_one_bar_runs_the_unweighted_fit(engine, method):
    X, y, _ = _decay()
    expression = ["*", "<constant>", "exp", "*", "<constant>", "x1"]
    fits = []
    for y_bars in (None, 250.0, np.full(y.size, 250.0)):
        np.random.seed(0)
        fits.append(Refiner(simplipy_engine=engine, n_variables=1).fit(expression, X, y, method=method, n_restarts=4,
                                                                       y_bars=y_bars))
    plain, scalar, per_point = fits
    assert plain.valid_fit
    for weighted in (scalar, per_point):
        assert np.array_equal(weighted.all_constants_values[0][0], plain.all_constants_values[0][0])
        assert weighted.loss == pytest.approx(plain.loss / 250.0 ** 2, rel=1e-12), "the loss is still chi2 per row"


# --- the estimator: ranking -----------------------------------------------------------------------------------------

def _two_regimes():  # type: ignore[no-untyped-def]
    """Precise points where y = 3 x, imprecise large ones where y grows like exp(x): a line through the origin fits the
    precise region, c * exp(x) the large values."""
    x = np.linspace(1.0, 10.0, 28)
    y = np.where(x <= 5.0, 3.0 * x, 0.1 * np.exp(x))
    s = np.where(x <= 5.0, 0.01, 100.0)
    return x.reshape(-1, 1), y, s


def test_the_weighted_ranking_prefers_the_fit_of_the_precise_points(engine, tokenizer, model):
    X, y, s = _two_regimes()
    laws = [PROPORTIONAL, GROWTH]
    plain = _estimator(engine, tokenizer, model, laws).fit(X, y, seed=0)
    weighted = _estimator(engine, tokenizer, model, laws).fit(X, y, seed=0, y_err=s)
    assert plain.best is not None and weighted.best is not None
    assert "exp" in plain.best.expression, "unweighted, the large values decide"
    assert "exp" not in weighted.best.expression, "weighted, the precise points decide"
    w = 1.0 / s ** 2
    assert weighted.best.constants == pytest.approx([np.sum(w * X[:, 0] * y) / np.sum(w * X[:, 0] ** 2)], rel=1e-8)
    _check_weighted_numbers(weighted, X, y, np.stack([s, s], axis=1))
    # the order is the library's one rule over the weighted fit term, and an offline re-rank reproduces it
    assert [c.score for c in weighted.rerank().candidates] == [c.score for c in weighted.candidates]
    front = weighted.rerank("pareto")
    assert front.candidates[0].expression == weighted.best.expression, "a front reads the same fit term"


def test_ranking_fvu_reads_the_weighted_fit_under_the_coverage_rule():
    plain = {"fvu": 0.5, "coverage": 1.0, "fvu_all": 0.5}
    assert ranking_fvu(plain) == 0.5
    assert ranking_fvu({**plain, "wfvu": None, "wfvu_all": None}) == 0.5
    assert ranking_fvu({**plain, "wfvu": 0.02, "wfvu_all": 0.02}) == 0.02
    partial = {"fvu": 0.5, "coverage": 0.5, "fvu_all": 0.4, "wfvu": 0.02, "wfvu_all": 0.04}
    assert ranking_fvu(partial) == pytest.approx(0.04 ** 0.5)
    rows = [{"name": "plain-better", "expression": ["x1"], "fvu": 0.01, "wfvu": 0.5, "wfvu_all": 0.5, "mdl": 1000.0,
             "constant_count": 0, "log_prob": None, "score": 0.0},
            {"name": "weighted-better", "expression": ["x2"], "fvu": 0.5, "wfvu": 0.01, "wfvu_all": 0.01, "mdl": 1000.0,
             "constant_count": 0, "log_prob": None, "score": 0.0}]
    assert order_rows(rows, resolve_ranking("mdl"), n_points=50)[0]["name"] == "weighted-better"


# --- chi2 / ndf on the result ---------------------------------------------------------------------------------------

def test_chi2_and_ndf_are_shown_saved_and_reranked(engine, tokenizer, model, tmp_path):
    X, y, s = _counts()
    bars = (0.8 * s, 1.3 * s)
    result = _estimator(engine, tokenizer, model, [LINE, PROPORTIONAL]).fit(X, y, seed=0, y_err=bars)
    _check_weighted_numbers(result, X, y, np.stack(bars, axis=1))
    line = next(c for c in result.candidates if len(c.constants) == 2)
    assert line.ndf == y.size - 2 and np.isfinite(line.chi2_ndf)
    frame = result.to_dataframe()
    for column in ("wfvu", "wfvu_all", "chi2", "ndf", "chi2_ndf"):
        assert frame[column].tolist() == [getattr(c, column) for c in result.candidates]
    fitted = [i for i, status in enumerate(result.ledger.fit_status) if status == 0]
    assert fitted and all(np.isfinite(result.ledger.chi2[i]) and result.ledger.ndf[i] > 0 for i in fitted)
    path = tmp_path / "result.pkl"
    result.save(path)
    loaded = FitResult.load(path)
    assert _snapshot(loaded) == _snapshot(result)
    assert [c.score for c in loaded.rerank().candidates] == [c.score for c in result.candidates]


def test_chi2_per_degree_of_freedom_is_nan_without_a_degree_of_freedom(engine, tokenizer, model):
    X = np.array([[1.0], [2.0]])
    y = np.array([5.0, 7.0])
    result = _estimator(engine, tokenizer, model, [LINE]).fit(X, y, seed=0, y_err=0.5)
    best = result.best
    assert best is not None and best.ndf == 0 and np.isnan(best.chi2_ndf)
    assert best.chi2 == pytest.approx(0.0, abs=1e-12)


# --- invalid bars ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [(0.0, 0.0), (np.nan, np.nan)])
def test_fit_refuses_rows_without_a_usable_bar(engine, tokenizer, model, bad):
    X, y, s = _counts()
    lower, upper = s.copy(), s.copy()
    lower[[2, 9, 11]], upper[[2, 9, 11]] = bad
    nsr = _estimator(engine, tokenizer, model, [LINE])
    with pytest.raises(ValueError, match="3 row") as error:
        nsr.fit(X, y, seed=0, y_err=(lower, upper))
    assert "error_weights='off'" in str(error.value)


def test_fit_refuses_a_negative_bar(engine, tokenizer, model):
    X, y, s = _counts()
    s = s.copy()
    s[4] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        _estimator(engine, tokenizer, model, [LINE]).fit(X, y, seed=0, y_err=s)


def test_a_row_without_y_needs_no_bar(engine, tokenizer, model):
    X, y, s = _counts()
    y, s = y.copy(), s.copy()
    y[6], s[6] = np.nan, np.nan
    with pytest.warns(RuntimeWarning, match="non-finite"):
        result = _estimator(engine, tokenizer, model, [LINE]).fit(X, y, seed=0, y_err=s)
    keep = np.isfinite(y)
    slope, intercept = np.polyfit(X[keep, 0], y[keep], 1, w=1.0 / s[keep])
    np.testing.assert_allclose(sorted(result.best.constants), sorted([intercept, slope]), rtol=1e-8)
    assert result.best.ndf == int(keep.sum()) - 2


def test_refine_config_validates_the_setting():
    assert RefineConfig().error_weights == "auto"
    assert RefineConfig(error_weights="off").as_dict()["error_weights"] == "off"
    with pytest.raises(ValueError, match="error_weights"):
        RefineConfig(error_weights="on")  # type: ignore[arg-type]


# --- every refinement path ------------------------------------------------------------------------------------------

def test_restarts_ladder_thaw_and_pruning_are_weighted(engine, tokenizer, model):
    """The constant ladder (inline and pool-bound), a typed-span thaw and constant-pruning variants all fit and score
    the weighted residual."""
    rng = np.random.default_rng(5)
    x = np.linspace(1.0, 6.0, 36)
    s = 0.05 * (1.0 + x ** 2)
    y = 2.0 * x ** 2 + 0.3 + s * rng.standard_normal(x.size)
    X = x.reshape(-1, 1)
    laws = [["+", "0.3", "*", "2.0", "pow", "x1", "2"], LINE]
    for ladder in (True, {"pool_bound": True}):
        nsr = _estimator(engine, tokenizer, model, laws, constant_ladder=ladder, typed_spans="freeze_then_free",
                         prune_constant_budget=1)
        result = nsr.fit(X, y, seed=0, y_err=s)
        assert any(c.spelling for c in result.candidates), "vacuous: the ladder must re-spell a constant"
        assert any(c.typed_thaw for c in result.candidates), "vacuous: the typed exponent must be thawed"
        assert any(c.pruned_variant for c in result.candidates), "vacuous: pruning must add a variant"
        _check_weighted_numbers(result, X, y, np.stack([s, s], axis=1))


def _parallel_problem():  # type: ignore[no-untyped-def]
    X, y, s = _decay()
    return X, y, (0.7 * s, 1.4 * s), [EXPONENTIAL, LINE, GROWTH, PROPORTIONAL]


def test_serial_and_parallel_workers_agree_under_weights(engine, tokenizer, model):
    X, y, bars, laws = _parallel_problem()
    refine = {"constant_ladder": {"pool_bound": True}}
    serial = _estimator(engine, tokenizer, model, laws, workers=0, **refine).fit(X, y, seed=0, y_err=bars)
    forked = _estimator(engine, tokenizer, model, laws, workers=2, **refine).fit(X, y, seed=0, y_err=bars)
    assert len(serial.candidates) >= 4
    assert _snapshot(forked) == _snapshot(serial)
    _check_weighted_numbers(serial, X, y, np.stack(bars, axis=1))


def test_the_persistent_pool_agrees_under_weights(engine, tokenizer, model):
    import multiprocessing
    if "fork" not in multiprocessing.get_all_start_methods():  # pragma: no cover
        pytest.skip("the persistent pool needs the 'fork' start method")
    X, y, bars, laws = _parallel_problem()
    refine = {"constant_ladder": {"pool_bound": True}}
    serial = _estimator(engine, tokenizer, model, laws, workers=0, **refine).fit(X, y, seed=0, y_err=bars)
    pooled = _estimator(engine, tokenizer, model, laws, workers=2, **refine)
    pooled._enable_persistent_refine_pool(target_device="cpu")
    try:
        assert pooled._refine_pool is not None, "vacuous: the persistent pool must be up"
        result = pooled.fit(X, y, seed=0, y_err=bars)
    finally:
        pooled.close()
    assert _snapshot(result) == _snapshot(serial)


def test_missing_values_fit_each_candidate_on_its_rows_with_their_bars(engine, tokenizer):
    rng = np.random.default_rng(7)
    n = 60
    X = rng.uniform(1.0, 5.0, size=(n, 2))
    s = rng.uniform(0.05, 2.0, size=n)
    y = 2.0 * X[:, 0] + 0.5 * X[:, 1] + s * rng.standard_normal(n)
    holes = np.zeros(n, dtype=bool)
    holes[::4] = True
    X[holes, 1] = np.nan
    model = _model(missing_values=True)
    result = _estimator(engine, tokenizer, model, [PROPORTIONAL, PLANE]).fit(X, y, seed=0, y_err=s)
    by_reads = {("x2" in c.expression): c for c in result.candidates}
    proportional, plane = by_reads[False], by_reads[True]
    # c * x1 reads no hole: every row, every bar
    w = 1.0 / s ** 2
    assert proportional.n_rows == n and proportional.coverage == 1.0
    assert proportional.constants == pytest.approx([np.sum(w * X[:, 0] * y) / np.sum(w * X[:, 0] ** 2)], rel=1e-8)
    # the plane is fitted on the rows where x2 is present, with those rows' bars
    rows = ~holes
    A = np.stack([X[rows, 0], X[rows, 1]], axis=1) / s[rows, None]
    solution, *_ = np.linalg.lstsq(A, y[rows] / s[rows], rcond=None)
    assert plane.n_rows == int(rows.sum()) and plane.coverage == pytest.approx(rows.mean())
    np.testing.assert_allclose(sorted(plane.constants), sorted(solution), rtol=1e-8)
    _check_weighted_numbers(result, X, y, np.stack([s, s], axis=1))
