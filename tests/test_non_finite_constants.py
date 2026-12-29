"""A fit with an infinite or NaN constant is a failed fit.

A constant can become infinite or NaN where the prediction does not show it: ``x1 + exp(c)`` at c = -inf is x1, and
``nan ** 0`` is 1. The loss is then finite, but the formula cannot be written. Such a candidate must not count as fitted,
must not stop the other candidates from being returned, and must be listed among the failed fits.
"""
import numpy as np
import pytest

from simplipy import SimpliPyEngine

from flash_ansr import FIT_FAILED, FIT_OK, FlashANSR, FlashANSRModel, OracleConfig
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.oracle import oracle_beams
from flash_ansr.refine import Refiner
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.paths import get_path

GOOD = ["+", "3.0", "*", "2.0", "x1"]                         # c0 + c1 * x1
HIDDEN_BY_EXP = ["+", "*", "2.0", "x1", "exp", "1.5"]         # c0 * x1 + exp(c1): c1 = -inf leaves c0 * x1
HIDDEN_BY_ZERO = ["*", "2.0", "*", "x1", "pow", "1.5", "x2"]  # c0 * x1 * c1 ** x2: c1 has no effect where x2 = 0


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("base", install=True)


@pytest.fixture(scope="module")
def estimator(engine):  # type: ignore[no-untyped-def]
    """An estimator whose candidates are exactly the given laws, refined in this process."""
    tokenizer = Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))
    model = FlashANSRModel.from_config(load_config(get_path("configs", "test", "model.yaml"))).eval()

    def build(*laws: list[str]) -> FlashANSR:
        nsr = FlashANSR(simplipy_engine=engine, flash_ansr_model=model, tokenizer=tokenizer,
                        generation_config=OracleConfig(expression=laws[0]),
                        refine={"n_restarts": 4, "constant_ladder": False, "typed_spans": "freeze"},
                        compute={"workers": 0}, model_directory=None)
        drawn = [oracle_beams(law, engine=engine, tokenizer=tokenizer) for law in laws]
        assert all(len(d[0]) == 1 for d in drawn), "every law must be a candidate"
        nsr._sample = lambda *args, **kwargs: tuple(  # type: ignore[method-assign]
            [item for d in drawn for item in d[k]] for k in range(4))
        return nsr

    return build


def _data() -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([np.linspace(1.0, 5.0, 40), np.zeros(40)])
    return X, 2.0 * X[:, 0]


@pytest.mark.parametrize("law, constant", [(HIDDEN_BY_EXP, -np.inf), (HIDDEN_BY_ZERO, np.inf), (HIDDEN_BY_ZERO, np.nan)])
def test_one_non_finite_candidate_does_not_cost_the_others(estimator, monkeypatch, law, constant) -> None:  # type: ignore[no-untyped-def]
    X, y = _data()
    operator = "exp" if law is HIDDEN_BY_EXP else "pow"
    fit, stand_ins = Refiner._fit, []

    def stand_in(pred_function, data, p0):  # type: ignore[no-untyped-def]
        """The real fitter, except that it returns ``constant`` for the hidden constant of ``law``."""
        compiled, = pred_function.args
        if operator not in compiled.__code__.co_names:
            return fit(pred_function, data, p0)
        values = np.array([2.0, constant])
        assert np.isfinite(pred_function(data.X, *values)).all(), "the prediction must hide the constant"
        stand_ins.append(values)
        return values, np.eye(2)

    monkeypatch.setattr(Refiner, "_fit", staticmethod(stand_in))
    result = estimator(GOOD, law).fit(X, y, seed=0)

    assert stand_ins, "vacuous: the stand-in was never used"
    assert len(result.candidates) == 1
    assert np.isfinite(result.candidates[0].constants).all()
    np.testing.assert_allclose(result.predict(X).reshape(-1), y, atol=1e-6)
    # listed as a valid expression whose fit failed, not dropped
    assert list(result.ledger.fit_status) == [FIT_OK, FIT_FAILED]


def _refiner(engine, fits) -> Refiner:  # type: ignore[no-untyped-def]
    return Refiner.from_serialized(simplipy_engine=engine, n_variables=1, expression=["+", "x1", "exp", "<constant>"],
                                   n_inputs=1, fits=[(np.array([c]), None, loss) for c, loss in fits],
                                   refine_scope="placeholders")


@pytest.mark.parametrize("constant", [np.inf, -np.inf, np.nan])
def test_a_non_finite_constant_is_never_a_valid_fit(engine, constant) -> None:  # type: ignore[no-untyped-def]
    assert _refiner(engine, [(constant, 0.0)]).valid_fit is False
    # another restart with finite constants is used, although its loss is higher
    refiner = _refiner(engine, [(constant, 0.0), (-3.0, 0.5)])
    assert refiner.valid_fit is True
    assert refiner.loss == 0.5
    assert refiner.all_constants_values[0][0].item() == -3.0


def test_finite_fits_keep_their_values_losses_and_order(engine) -> None:  # type: ignore[no-untyped-def]
    refiner = _refiner(engine, [(1.0, 3.0), (-1e308, 0.25), (5e-324, np.nan), (2.0, 1.0)])
    assert [(c.item(), loss) for c, _, loss in refiner.all_constants_values[:3]] == [(-1e308, 0.25), (2.0, 1.0), (1.0, 3.0)]
    assert np.isnan(refiner.all_constants_values[3][-1])
    assert refiner.loss == 0.25 and refiner.valid_fit is True
