import numpy as np
import pytest
from simplipy import SimpliPyEngine

from flash_ansr.refine import Refiner


def test_transform_gracefully_handles_missing_constants() -> None:
    engine = SimpliPyEngine.load('acj-4-llm_0.15', install=True)
    refiner = Refiner(simplipy_engine=engine, n_variables=1)
    refiner.constants_symbols = ['C_0', 'C_1']
    refiner._all_constants_values = [(np.array([0.5, -0.25]), np.eye(2), 0.0)]

    expression = ['+', '<constant>', '*', '<constant>', '<constant>']

    transformed = refiner.transform(expression, nth_best_constants=0, return_prefix=True, precision=2)

    assert len(transformed) == len(expression)
    assert transformed[:3] == ['+', '0.5', '*']
    assert transformed[3] == '-0.25'
    assert transformed[4] == '<constant>'


def test_all_constants_values_public_property() -> None:
    # B3: the public accessor mirrors the fit attempts (best-first (constants, cov, loss) tuples), so
    # srbf baselines can read it instead of the private `_all_constants_values`.
    engine = SimpliPyEngine.load('acj-4-llm_0.15', install=True)
    refiner = Refiner(simplipy_engine=engine, n_variables=1)
    assert refiner.all_constants_values == []
    fits = [(np.array([0.5]), np.eye(1), 0.1), (np.array([1.0]), np.eye(1), 0.9)]
    refiner._all_constants_values = fits
    assert refiner.all_constants_values is refiner._all_constants_values
    assert len(refiner.all_constants_values) == 2
    assert float(refiner.all_constants_values[0][-1]) == 0.1   # best (lowest loss) first


def test_fit_discards_mismatched_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = SimpliPyEngine.load('acj-4-llm_0.15', install=True)
    refiner = Refiner(simplipy_engine=engine, n_variables=1)

    expression = ['+', '<constant>', '<constant>']
    X = np.ones((4, 1), dtype=np.float32)
    y = np.ones((4, 1), dtype=np.float32)

    def fake_fit(self: Refiner, *args, **kwargs):
        return np.array([1.0]), np.eye(1)

    monkeypatch.setattr(Refiner, "_fit", fake_fit)

    refiner.fit(expression=expression, X=X, y=y)

    assert refiner._all_constants_values == []
    assert refiner.valid_fit is False


@pytest.mark.parametrize(
    "method",
    [
        'curve_fit_lm',
        'minimize_bfgs',
        'minimize_lbfgsb',
        'minimize_neldermead',
        'minimize_powell',
        'least_squares_trf',
        'least_squares_dogbox',
    ],
)
def test_fit_supports_multiple_optimizers(method: str) -> None:
    engine = SimpliPyEngine.load('acj-4-llm_0.15', install=True)
    refiner = Refiner(simplipy_engine=engine, n_variables=1)

    expression = ['+', 'x1', '<constant>']
    X = np.linspace(0, 2, 5, dtype=np.float64).reshape(-1, 1)
    y = (X[:, 0] + 3.0).reshape(-1, 1)

    optimizer_kwargs: dict[str, object] = {}
    if method == 'curve_fit_lm':
        optimizer_kwargs = {'maxfev': 200}
    elif method.startswith('minimize_'):
        optimizer_kwargs = {'options': {'maxiter': 200}}
    elif method.startswith('least_squares_'):
        optimizer_kwargs = {'max_nfev': 200}

    refiner.fit(expression=expression, X=X, y=y, method=method, optimizer_kwargs=optimizer_kwargs)

    preds = refiner.predict(X)
    assert refiner.valid_fit is True
    assert np.isfinite(preds).all()
    mse = float(np.mean((preds.flatten() - y.flatten()) ** 2))
    assert mse < 1e-3


def test_constant_free_candidate_is_a_valid_fit() -> None:
    # The zero-constant early path returned with valid_fit still at its __init__ False,
    # so every constant-free beam was discarded by the refinement workers. Beams that
    # carry constants mask it
    # (beams nearly always carry constants); v24's tagged emissions surfaced it as
    # whole-problem ConvergenceErrors.
    engine = SimpliPyEngine.load('acj-4-llm_0.15', install=True)
    refiner = Refiner(simplipy_engine=engine, n_variables=2)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 2))
    y = (X[:, 1] - X[:, 0]).reshape(-1, 1)
    refiner.fit(expression=['-', 'x2', 'x1'], X=X, y=y, n_restarts=2,
                method='curve_fit_lm', p0=None, p0_noise='normal',
                p0_noise_kwargs=None, converge_error='raise')
    assert refiner.valid_fit
    assert len(refiner._all_constants_values) == 1
    assert refiner.loss == pytest.approx(0.0, abs=1e-12)


def test_constant_free_candidate_with_nan_image_stays_invalid() -> None:
    engine = SimpliPyEngine.load('acj-4-llm_0.15', install=True)
    refiner = Refiner(simplipy_engine=engine, n_variables=1)
    X = np.full((16, 1), -2.0)
    y = np.ones((16, 1))
    refiner.fit(expression=['log', 'x1'], X=X, y=y, n_restarts=2,
                method='curve_fit_lm', p0=None, p0_noise='normal',
                p0_noise_kwargs=None, converge_error='ignore')
    assert not refiner.valid_fit
