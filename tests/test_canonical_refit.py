"""A collapse that merges constants is fitted again as itself: the carried values are only where the fit of the
longer form stopped. Constants that enter only through their product make a degenerate fit, and on Coulomb's law
``x1 / (c1 * c2 * c3 * x2)`` stops at an FVU near 2 from every start, while the merged ``c * x1 / x2`` fits exactly."""
import numpy as np
import pytest
from simplipy import SimpliPyEngine

import flash_ansr.flash_ansr as fa
from flash_ansr.flash_ansr import _refine_candidate_worker, canonicalize_fitted
from flash_ansr.hybrid.candidates import pysr_candidates
from flash_ansr.refine import Refiner

COULOMB = 1.0 / (4.0 * np.pi * 8.8541878128e-12)
PRODUCT = ["/", "x1", "*", "*", "*", "<constant>", "<constant>", "<constant>", "x2"]
SEARCH = {"n_restarts": 8, "p0_noise": "normal", "p0_noise_kwargs": {"loc": 0.0, "scale": 5.0}}


@pytest.fixture(scope="module")
def engine():
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


@pytest.fixture(scope="module")
def coulomb():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 10, (128, 2))
    return X, COULOMB * X[:, 0] / X[:, 1]


def _fit(engine, expression, X, y, p0):
    r = Refiner(simplipy_engine=engine, n_variables=X.shape[1])
    r.fit(expression, X, y, p0=np.asarray(p0, dtype=float), p0_noise=None, p0_noise_kwargs=None, n_restarts=1,
          method="curve_fit_lm", converge_error="ignore", refine_scope="fittable")
    assert r.valid_fit
    return r


def _fvu(refiner, y):
    return float(refiner.all_constants_values[0][-1]) / float(np.var(y))


def test_a_three_constant_product_merged_to_one_recovers_the_law(engine, coulomb):
    X, y = coulomb
    stalled = _fit(engine, PRODUCT, X, y, [2.0, -1.5, 0.5])
    assert _fvu(stalled, y) > 1.0                                             # the product fit stalls

    carried, canonical, changed, same_slots = canonicalize_fitted(engine, stalled, PRODUCT, X, n_variables=2)
    assert changed and not same_slots and canonical == ["/", "*", "<constant>", "x1", "x2"]
    assert _fvu(carried, y) == pytest.approx(_fvu(stalled, y))                # without the targets: the stall, carried

    refit, canonical, changed, same_slots = canonicalize_fitted(engine, stalled, PRODUCT, X, n_variables=2, y=y,
                                                                seed=0, **SEARCH)
    assert changed and not same_slots and canonical == ["/", "*", "<constant>", "x1", "x2"]
    assert _fvu(refit, y) < 1e-20
    np.testing.assert_allclose(refit.all_constants_values[0][0], [COULOMB], rtol=1e-9)
    np.testing.assert_allclose(refit.predict(X).reshape(-1), y, rtol=1e-9)


@pytest.mark.parametrize("p0", [[2.0, -1.5, 0.5], [2.0, 1.5, 0.5], [-2.0, -1.5, 0.5], [0.5, 0.5, 0.5],
                                [1.39, -2.69, -0.92], [0.21, -1.86, -0.06]])
def test_a_merge_never_makes_a_fit_worse(engine, coulomb, p0):
    """Whichever canonical form the stalled values collapse to (one slot, a ratio of two, a constant left in the
    denominator), the loss after the refit is at most the carried one."""
    X, y = coulomb
    stalled = _fit(engine, PRODUCT, X, y, p0)
    refit, _, changed, same_slots = canonicalize_fitted(engine, stalled, PRODUCT, X, n_variables=2, y=y, seed=0, **SEARCH)
    assert changed and not same_slots
    assert refit.all_constants_values[0][-1] <= stalled.all_constants_values[0][-1]


def test_a_worse_refit_is_not_taken(engine, coulomb, monkeypatch):
    """The refits compete with the carried fit on loss: one that ends worse leaves the carried values."""
    X, y = coulomb
    stalled = _fit(engine, PRODUCT, X, y, [2.0, -1.5, 0.5])
    carried, *_ = canonicalize_fitted(engine, stalled, PRODUCT, X, n_variables=2)
    worse = 2.0 * float(carried.all_constants_values[0][-1]) + 1.0     # above the stall's loss (y is near 1e10)

    class WorseRefiner(Refiner):
        def fit(self, *args, **kwargs):
            out = super().fit(*args, **kwargs)
            self._assign_fits([(np.asarray(v) * 3.0, c, worse) for v, c, _ in self._all_constants_values])
            return out

    monkeypatch.setattr(fa, "Refiner", WorseRefiner)
    kept, _, changed, _ = canonicalize_fitted(engine, stalled, PRODUCT, X, n_variables=2, y=y, seed=0, **SEARCH)
    assert changed
    np.testing.assert_array_equal(kept.all_constants_values[0][0], carried.all_constants_values[0][0])
    assert kept.all_constants_values[0][-1] == carried.all_constants_values[0][-1]


def test_a_seeded_refit_is_deterministic_and_leaves_the_global_stream(engine):
    """`c1 * sin(c2 * c3 * x1)` merges to `c * sin(c * x1)`, whose fit is multimodal in the frequency, so the restart
    search decides the refit: the same seed gives the same bits, another seed other starts, and the caller's numpy
    stream is where it was. (The Coulomb product merges to ONE constant under simplipy >= 0.15.2, a linear fit
    every start solves to the same bits, so it cannot show the seed.)"""
    expression = ["*", "<constant>", "sin", "*", "*", "<constant>", "<constant>", "x1"]
    rng = np.random.default_rng(7)
    X = rng.uniform(-3, 3, (128, 1))
    y = 2.0 * np.sin(3.0 * X[:, 0])
    stalled = _fit(engine, expression, X, y, [1.0, 1.0, 1.0])

    def run(seed):
        refit, canonical, _, _ = canonicalize_fitted(engine, stalled, expression, X, n_variables=1, y=y, seed=seed,
                                                     **SEARCH)
        assert canonical == ["*", "<constant>", "sin", "*", "<constant>", "x1"]
        values, _, loss = refit.all_constants_values[0]
        return np.asarray(values).tobytes(), float(loss)

    first = run(0)
    assert run(0) == first
    assert any(run(seed) != first for seed in (1, 2, 3))                      # the seed reaches the restart search

    np.random.seed(123)
    run(0)
    after = np.random.random()
    np.random.seed(123)
    assert after == np.random.random()


@pytest.mark.parametrize("expression, law, same_slots", [
    # `c1 * x2 + c2 * (x1 / x1)` -> `5/2 * x2 + 3/2`: shorter, two slots before and after
    (["+", "*", "<constant>", "x2", "*", "<constant>", "/", "x1", "x1"], lambda X: 2.5 * X[:, 1] + 1.5, True),
    # `c * x1 / x1 + x2` -> `x2 + 5/2`: one slot before and after. Before simplipy 0.15.2 the canon wrote the exact
    # 2.5 as `/ 5 2`, two literal sites, so one slot became two; a fraction is one token now.
    (["+", "*", "<constant>", "/", "x1", "x1", "x2"], lambda X: 2.5 + X[:, 1], True),
])
def test_without_a_merge_nothing_is_refitted(engine, monkeypatch, expression, law, same_slots):
    """A collapse that does not merge constants carries the fit as before, with or without the targets, and runs
    no fit."""
    rng = np.random.default_rng(5)
    X = rng.uniform(1, 3, (64, 2))
    y = law(X)
    fitted = _fit(engine, expression, X, y, [2.0] * expression.count("<constant>"))
    plain = canonicalize_fitted(engine, fitted, expression, X, n_variables=2)
    assert plain[2] and plain[3] == same_slots and len(plain[0].slot_indices) >= expression.count("<constant>")

    calls = []

    class CountingRefiner(Refiner):
        def fit(self, *args, **kwargs):
            calls.append(args)
            return super().fit(*args, **kwargs)

    monkeypatch.setattr(fa, "Refiner", CountingRefiner)
    with_targets = canonicalize_fitted(engine, fitted, expression, X, n_variables=2, y=y, seed=0, **SEARCH)
    assert calls == []
    assert with_targets[1:] == plain[1:]
    np.testing.assert_array_equal(with_targets[0].all_constants_values[0][0], plain[0].all_constants_values[0][0])
    assert with_targets[0].all_constants_values[0][-1] == plain[0].all_constants_values[0][-1]


def test_the_worker_scores_the_refitted_form(engine, coulomb):
    """The refine worker takes the loss, FVU and score after the canonicalization: the stalled product fit
    comes out as the law, with the law's constant."""
    X, y = coulomb
    payload = {
        "simplipy_engine": engine, "expression": list(PRODUCT), "n_variables": 2, "X": X, "y": y.reshape(-1, 1),
        "n_restarts": 1, "method": "curve_fit_lm", "p0": [2.0, -1.5, 0.5], "p0_noise": "normal",
        "p0_noise_kwargs": {"loc": 0, "scale": 1}, "converge_error": "ignore", "numpy_errors": "ignore",
        "y_variance": float(np.var(y)), "ranking_weights": {"mdl": 1e-2}, "log_prob": -1.0, "constant_count": 0,
        "complexity": None, "metadata_snapshot": None, "raw_beam": [1], "beam": [1], "raw_beam_decoded": "",
        "refine_scope": "fittable", "constant_ladder": None, "seed": 0,
    }
    result, warning = _refine_candidate_worker(payload)
    assert warning is None and result is not None
    assert result["expression"] == ["/", "*", "<constant>", "x1", "x2"]
    assert result["expression_as_fitted"] == PRODUCT
    assert result["fvu"] < 1e-20
    np.testing.assert_allclose(result["fits"][0][0], [COULOMB], rtol=1e-9)


def test_a_pysr_entry_is_refitted_after_its_merge(engine, coulomb):
    """The hybrid's PySR candidates take the same path: PySR's three-constant product is fitted, merged and
    fitted again, and enters the pool as the law."""
    X, y = coulomb
    rows = pysr_candidates([{"equation": "v1 / (2.0 * -1.5 * 0.5 * v2)"}], engine=engine, weights={"mdl": 1e-2},
                           x_support=X, y_fit=y, x_val=X[:8], variables=["v1", "v2"], refine={"constant_ladder": None})
    assert len(rows) == 1 and rows[0]["fvu"] < 1e-20
    np.testing.assert_allclose(rows[0]["constants"], [COULOMB], rtol=1e-9)
