"""The refiner fits a formula written with a defined function (SimpliPy 0.15's ``sqrt``, ``logn``, ``cot``, ...).

A ground truth taken as its authors wrote it keeps the defined head; the refiner compiles it through the engine's
``as_code``, which runs each defined function as its definition. The realization conversion alone
(``prefix_to_infix(..., realization=True)``) left ``sqrt`` an unknown name, and every fit of such a formula failed.
"""
import numpy as np
import pytest
from simplipy import SimpliPyEngine

from flash_ansr.refine import Refiner


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load('acj-4-llm_0.16', install=True)


@pytest.mark.parametrize("expression, truth, low, high, scope, constants", [
    (['*', '<constant>', 'sqrt', 'x1'], lambda x: 2.5 * np.sqrt(x), 0.5, 4.0, 'fittable', [2.5]),
    (['*', '<constant>', 'logn', '10', 'x1'], lambda x: 3.0 * np.log10(x), 0.5, 4.0, 'placeholders', [3.0]),
    (['*', '<constant>', 'cot', 'x1'], lambda x: 0.7 / np.tan(x), 0.3, 1.3, 'fittable', [0.7]),
])
def test_fit_a_defined_head(engine: SimpliPyEngine, expression, truth, low, high, scope, constants) -> None:
    X = np.linspace(low, high, 64).reshape(-1, 1)
    y = truth(X)
    refiner = Refiner(simplipy_engine=engine, n_variables=1)
    refiner.fit(expression=expression, X=X, y=y, refine_scope=scope)
    assert refiner.valid_fit
    np.testing.assert_allclose(refiner.all_constants_values[0][0], constants, rtol=1e-6)
    np.testing.assert_allclose(refiner.predict(X), y, rtol=1e-6)


def test_compiled_function_is_the_definition(engine: SimpliPyEngine) -> None:
    # nothing to fit: the compiled function is the expression's value, a defined head computed as its definition
    X = np.linspace(0.5, 4.0, 16).reshape(-1, 1)
    refiner = Refiner(simplipy_engine=engine, n_variables=1)
    refiner.fit(expression=['+', 'sqrt', 'x1', 'logn', '2', 'x1'], X=X, y=np.sqrt(X) + np.log2(X), refine_scope='placeholders')
    np.testing.assert_allclose(refiner.predict(X), np.sqrt(X) + np.log2(X), rtol=1e-12)
