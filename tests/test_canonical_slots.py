"""A canonical form keeps its fitted values adjustable. A literal of the canonical form that holds a fitted value
(alone, or merged with a value the fit kept as written) is a slot, also after a fit under ``'placeholders'``; a
written value stays written, also where the canon re-spells it (``* 1/2 x1`` -> ``/ x1 2``)."""
import numpy as np
import pytest
from simplipy import SimpliPyEngine

import flash_ansr.flash_ansr as harness
from flash_ansr.flash_ansr import canonicalize_fitted, respell_result
from flash_ansr.refine import Refiner
from flash_ansr.scoring import score_row
from flash_ansr.spelling import ConstantLadderConfig


@pytest.fixture(scope="module")
def engine():
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


def _carried(engine, expression, values, loss=0.0):
    return Refiner.from_serialized(simplipy_engine=engine, n_variables=1, expression=list(expression), n_inputs=1,
                                   fits=[(np.asarray(values, dtype=float), None, float(loss))],
                                   refine_scope="placeholders")


def _data(n=40):
    X = np.random.default_rng(0).uniform(0.5, 3.0, (n, 1))
    return X, 1.3 * X[:, 0]


def _realized(engine, expression, values):
    refiner = _carried(engine, expression, values)
    return list(refiner.transform(expression=list(expression), return_prefix=True, variable_mapping=None))


class TestCanonicalizeUnderPlaceholders:
    def test_a_fitted_value_merged_with_a_written_one_is_a_slot(self, engine):
        X, _ = _data()
        expression = ["*", "2", "*", "<constant>", "x1"]
        fitted = _carried(engine, expression, [0.65])
        carried, canonical, changed, same = canonicalize_fitted(engine, fitted, expression, X, n_variables=1,
                                                                refine_scope="placeholders")
        assert changed and same and canonical == ["*", "<constant>", "x1"]
        np.testing.assert_allclose(carried.all_constants_values[0][0], [1.3], rtol=1e-12)
        np.testing.assert_allclose(carried.predict(X).reshape(-1), fitted.predict(X).reshape(-1), rtol=1e-12)

    @pytest.mark.parametrize("expression, values, kept, fitted_value", [
        # the canon writes `* 1/2 x1` as `/ x1 2`: the 2 is the written 1/2, the 0.8 the merged c1 c2
        (["+", "sin", "*", "1/2", "x1", "*", "<constant>", "*", "<constant>", "x1"], [2.0, 0.4], "2", 0.8),
        # and `+ x1 -3` as `- x1 3`: the 3 is the written -3, the 1.8 the merged x1 + c1 c2 x1
        (["+", "+", "x1", "-3", "*", "<constant>", "*", "<constant>", "x1"], [2.0, 0.4], "3", 1.8),
    ])
    @pytest.mark.parametrize("pass_written", [False, True])
    def test_a_written_value_the_canon_re_spells_stays_written(self, engine, expression, values, kept, fitted_value,
                                                               pass_written):
        X, _ = _data()
        fitted = _carried(engine, expression, values)
        written = [tok for tok in expression if tok not in ("<constant>", "x1", "+", "*", "sin")] if pass_written else ()
        carried, canonical, changed, same = canonicalize_fitted(engine, fitted, expression, X, n_variables=1,
                                                                refine_scope="placeholders", written=written)
        assert changed and not same
        assert canonical.count("<constant>") == 1 and kept in canonical
        np.testing.assert_allclose(carried.all_constants_values[0][0], [fitted_value], rtol=1e-12)
        np.testing.assert_allclose(carried.predict(X).reshape(-1), fitted.predict(X).reshape(-1), rtol=1e-12)

    @pytest.mark.parametrize("c, canonical_form", [
        (1.0, ["*", "2", "x1"]),           # 2 c = 2: the written 2 itself
        (-1.0, ["*", "-2", "x1"]),         # 2 c = -2: its negative
        (0.25, ["/", "x1", "2"]),          # 2 c = 1/2, spelled `/ x1 2`: its reciprocal
    ])
    def test_a_fitted_value_equal_to_a_written_one_up_to_sign_or_reciprocal_is_read_as_written(self, engine, c,
                                                                                               canonical_form):
        """The documented limit of the match: the merged value cannot be told from the written 2, so it stays
        verbatim and the canonical form has no slot (ndf counts it as written)."""
        X, _ = _data()
        expression = ["*", "2", "*", "<constant>", "x1"]
        fitted = _carried(engine, expression, [c])
        carried, canonical, changed, same = canonicalize_fitted(engine, fitted, expression, X, n_variables=1,
                                                                refine_scope="placeholders")
        assert changed and not same and canonical == canonical_form
        assert np.asarray(carried.all_constants_values[0][0]).size == 0
        np.testing.assert_allclose(carried.predict(X).reshape(-1), fitted.predict(X).reshape(-1), rtol=1e-12)

    def test_a_collapse_of_placeholders_keeps_a_slot(self, engine):
        X, _ = _data()
        expression = ["/", "*", "<constant>", "x1", "<constant>"]
        carried, canonical, changed, same = canonicalize_fitted(engine, _carried(engine, expression, [2.6, 2.0]),
                                                                expression, X, n_variables=1,
                                                                refine_scope="placeholders")
        assert changed and not same and canonical == ["*", "<constant>", "x1"]
        np.testing.assert_allclose(carried.all_constants_values[0][0], [1.3], rtol=1e-12)

    def test_a_merge_under_placeholders_is_refit(self, engine, monkeypatch):
        X, y = _data()
        expression = ["*", "2", "*", "<constant>", "*", "<constant>", "x1"]
        values = [2.0, 0.3]                                            # 2 c1 c2 = 1.2, off the optimum 1.3
        loss = float(np.mean((1.2 * X[:, 0] - y) ** 2))
        calls = []
        real = harness._refit_merged
        monkeypatch.setattr(harness, "_refit_merged", lambda *a, **k: calls.append(1) or real(*a, **k))
        carried, canonical, changed, same = canonicalize_fitted(engine, _carried(engine, expression, values, loss),
                                                                expression, X, n_variables=1,
                                                                refine_scope="placeholders", y=y, seed=0)
        assert changed and not same and canonical == ["*", "<constant>", "x1"]
        assert calls == [1]                                            # the merged form is fitted as itself
        np.testing.assert_allclose(carried.all_constants_values[0][0], [1.3], rtol=1e-8)


def _ladder_case(engine, *, sigma):
    """A parent ``c1 * (c2 * x1)`` on y = 1.3 x1, and a ladder round that spells c1 = 2."""
    X, y = _data()
    parent_expression = ["*", "<constant>", "*", "<constant>", "x1"]
    payload = {
        "constant_ladder": ConstantLadderConfig.from_mapping(True), "ranking_weights": {"mdl": 1e-2},
        "expression": parent_expression, "log_prob": -1.0, "y_variance": float(np.var(y)), "n_variables": 1,
        "method": "curve_fit_lm", "n_restarts": 1, "p0_noise": None, "p0_noise_kwargs": None, "y_sigma": None,
    }
    if sigma is not None:
        bars = np.full(X.shape[0], sigma)
        payload.update({"y_sigma": bars, "y_weighted_variance": float(np.var(y / bars))})
    step_expression = ["*", "2", "*", "<constant>", "x1"]
    step = {"expression": step_expression, "refiner": _carried(engine, step_expression, [0.65]),
            "constant_count": 1, "complexity": 5, "mdl": 30000.0, "fvu": 1e-30, "score": -20.0,
            "spelling": "c0=2", "replaces_parent": False}
    result = {"fvu": 1e-30, "wfvu": 1e-30, "mdl": 31000.0, "score": -19.0}
    return payload, _carried(engine, parent_expression, [2.0, 0.65]), X, y, result, step


@pytest.mark.parametrize("sigma", [None, 0.1])
def test_the_ladder_child_keeps_its_fitted_constant_and_scores_as_before(engine, monkeypatch, sigma):
    payload, parent, X, y, result, step = _ladder_case(engine, sigma=sigma)
    rounds = iter([step])
    monkeypatch.setattr(harness, "respell_fitted_candidate", lambda **_: next(rounds, None))
    child = respell_result(payload, engine, parent, X, y, result)
    # the canonical form of `* 2 * c x1` is `* c x1`: the fitted 0.65 merged with the written 2 is a slot
    assert child["expression"] == ["*", "<constant>", "x1"]
    assert len(child["fits"]) == 1
    np.testing.assert_allclose(child["fits"][0][0], [1.3], rtol=1e-12)
    # the same row as before otherwise: realized expression `* 1.3 x1`, one constant, length 3, the same score
    assert _realized(engine, child["expression"], child["fits"][0][0]) == ["*", "1.3", "x1"]
    assert child["constant_count"] == 1 and child["complexity"] == 3
    coded = (harness._coded_fit(payload, step["fvu"]) if sigma is None
             else harness._coded_weighted_fit(payload, step["fvu"]))
    assert child["score"] == score_row({"fvu": step["fvu"], **coded, "expression": payload["expression"],
                                        "constant_count": 1, "log_prob": payload["log_prob"], "mdl": step["mdl"]},
                                       payload["ranking_weights"])
    if sigma is not None:
        assert child["ndf"] == X.shape[0] - 1                          # the fitted value counts as fitted
