"""The GP stage's regressor: built over the 23-operator vocabulary with the seeds forwarded (a fake
PySRRegressor records the kwargs); the real Julia search only under
``FLASH_ANSR_HYBRID_JULIA=1 pytest -p no:faulthandler`` (why: see ``needs_julia``)."""
import importlib.util
import os
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import flash_ansr.hybrid.pysr_model as pm

# Without ``-p no:faulthandler`` these tests pass and their results are complete, but Python can end with a segmentation
# fault while it closes: Julia pauses its threads with a memory fault that its own signal handler catches, and pytest's
# faulthandler plugin removes that handler when the session ends. See https://github.com/JuliaPy/PythonCall.jl/pull/818
needs_julia = pytest.mark.skipif(
    os.environ.get("FLASH_ANSR_HYBRID_JULIA") != "1",
    reason="set FLASH_ANSR_HYBRID_JULIA=1 and run pytest with -p no:faulthandler to run the Julia search")

# The iterations end the real searches below, except in the test of the time limit itself; elsewhere the limit is only a
# safety net. The first search of a process can take minutes on a busy machine, because Julia compiles it, and with a
# short limit it can come back without a formula.
SAFETY_LIMIT_S = 3600


class _FakeRegressor:
    last = None

    def __init__(self, **kwargs):
        _FakeRegressor.last = kwargs


def test_create_model_forwards_vocabulary_and_guesses(monkeypatch):
    no_export = object()
    monkeypatch.setattr(pm, "_require_pysr", lambda: _FakeRegressor)
    monkeypatch.setattr(pm, "_define_rootn", lambda: None)               # no Julia here
    monkeypatch.setattr(pm, "_no_export_spec", lambda: no_export)
    settings = pm.PySRSettings.from_mapping({"maxsize": 20, "populations": 4})
    pm.create_model(timeout_in_seconds=7.4, niterations=10, settings=settings, guesses=["(v1 + 1.0)"])
    kw = _FakeRegressor.last
    assert kw["timeout_in_seconds"] == 7 and kw["niterations"] == 10 and kw["maxsize"] == 20 and kw["populations"] == 4
    assert kw["unary_operators"] == pm.UNARY_OPERATORS and kw["binary_operators"] == pm.BINARY_OPERATORS
    assert kw["guesses"] == ["(v1 + 1.0)"] and kw["model_selection"] == "best"
    assert kw["expression_spec"] is no_export                            # no sympy/numpy exports of the hall of fame
    pm.create_model(timeout_in_seconds=0.2, niterations=1)
    assert _FakeRegressor.last["timeout_in_seconds"] == 1 and "guesses" not in _FakeRegressor.last
    own = object()                                                       # an explicit spec in the settings wins
    pm.create_model(timeout_in_seconds=1, niterations=1, settings=pm.PySRSettings.from_mapping({"expression_spec": own}))
    assert _FakeRegressor.last["expression_spec"] is own


def test_the_warmup_fit_has_a_guess_in_its_own_variable(monkeypatch):
    """Julia compiles PySR's code for guesses at the first fit that has any, and the hybrid's searches have them."""
    fits = []

    class _Regressor(_FakeRegressor):
        def fit(self, X, y, variable_names):
            fits.append(variable_names)

    monkeypatch.setattr(pm, "_require_pysr", lambda: _Regressor)
    monkeypatch.setattr(pm, "_define_rootn", lambda: None)
    monkeypatch.setattr(pm, "_no_export_spec", object)
    pm.warmup()
    assert fits == [["x0"]] and _FakeRegressor.last["guesses"] == ["(2.0 * x0)"]


def test_rootn_is_defined_once_and_no_fit_defines_it_again(monkeypatch):
    """Two fits on different data: Julia gets the definition of ``rootn`` once, and PySR gets its name. The fake fit
    treats its operators as PySR's does; the fake Julia is a list of the definitions it was given."""
    definitions, fits = [], []

    class _Regressor:
        def __init__(self, **kwargs):
            self.operators = [*kwargs["unary_operators"], *kwargs["binary_operators"]]

        def fit(self, X, y, variable_names):
            for operator in self.operators:
                if "(" in operator:                                      # PySR's own test for an inline definition
                    julia.seval(operator)
            fits.append(X.shape)
            self.equations_ = pd.DataFrame([{"complexity": 1, "loss": 0.0, "score": 0.0, "equation": variable_names[0]}])

        def get_best(self):
            return self.equations_.iloc[0]

    julia = SimpleNamespace(seval=definitions.append)
    pysr, julia_import = ModuleType("pysr"), ModuleType("pysr.julia_import")
    pysr.PySRRegressor, julia_import.jl = _Regressor, julia
    monkeypatch.setitem(sys.modules, "pysr", pysr)
    monkeypatch.setitem(sys.modules, "pysr.julia_import", julia_import)
    spec = importlib.util.spec_from_file_location("pysr_model_in_a_new_process", pm.__file__)
    fresh = importlib.util.module_from_spec(spec)                        # nothing is defined yet, as in a new process
    monkeypatch.setitem(sys.modules, spec.name, fresh)
    spec.loader.exec_module(fresh)
    monkeypatch.setattr(fresh, "_no_export_spec", object)

    rng = np.random.default_rng(0)
    for n, names in ((16, ["v1"]), (24, ["v1", "v2"])):
        X = rng.uniform(1, 2, size=(n, len(names)))
        out = fresh.run_pysr(X, np.cbrt(X[:, 0]), names, timeout_in_seconds=1, niterations=1)
        assert out["error"] is None and out["expression"] == "v1"
        assert definitions == [fresh.ROOTN_JULIA]
    assert fits == [(16, 1), (24, 2)]


@needs_julia
def test_real_fits_share_one_definition_of_rootn():
    """Two real fits on different data: Julia's method of ``rootn`` is the one from before the first fit."""
    from pysr.julia_import import jl

    rng = np.random.default_rng(3)
    methods = []
    for n in (32, 48):
        x = rng.uniform(1, 2, size=(n, 1))
        out = pm.run_pysr(x, np.cbrt(x[:, 0]), ["v1"], timeout_in_seconds=SAFETY_LIMIT_S, niterations=1, settings=pm.PySRSettings(warmup=False))
        assert out["error"] is None and out["equations"]
        methods.append(int(jl.seval("(m = methods(rootn); length(m) == 1 ? Int(first(m).primary_world) : -1)")))
    assert methods[0] == methods[1] != -1


@needs_julia
def test_rootn_in_julia_follows_the_table():
    """Odd index = signed root, even = NaN on negatives, negative = reciprocal, index 0, non-integer or >= 2^53 = NaN."""
    from pysr.julia_import import jl

    pm._define_rootn()
    nan, inf = float("nan"), float("inf")
    table = [(8, 3, 2), (-8, 3, -2), (8, -3, 0.5), (-8, -3, -0.5), (16, 4, 2), (-16, 4, nan), (16, -2, 0.25), (-16, -2, nan),
             (5, 1, 5), (-5, 1, -5), (0, 3, 0), (0, -3, inf), (5, 0, nan), (4, 2.5, nan), (4, inf, nan), (4, nan, nan),
             (4, 1e33, nan), (-4, 1e33, nan), (4, -1e33, nan), (4, 2.0 ** 53, nan), (inf, 3, inf), (-inf, 3, -inf), (nan, 3, nan)]
    for kind in ("Float32", "Float64"):
        root = jl.seval(f"(x, n) -> Float64(rootn({kind}(x), {kind}(n)))")
        for x, n, value in table:
            np.testing.assert_allclose(root(float(x), float(n)), value, rtol=1e-6, equal_nan=True, err_msg=f"{kind} rootn({x}, {n})")


@needs_julia
def test_real_search_returns_a_hall_of_fame():
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, size=(64, 2))
    y = 1.5 * x[:, 0] + 2.0
    out = pm.run_pysr(x, y, ["v1", "v2"], timeout_in_seconds=SAFETY_LIMIT_S, niterations=5, guesses=["((1.5 * v1) + 2.0)"],
                      settings=pm.PySRSettings(warmup=False))
    assert out["error"] is None and out["expression"] and out["equations"] and out["wall_s"] > 0
    assert {"complexity", "loss", "score", "equation"} <= set(out["equations"][0])


@needs_julia
def test_the_time_limit_ends_a_real_search():
    """A timed fit of the hybrid relies on PySR to stop at ``timeout_in_seconds``."""
    rng = np.random.default_rng(4)
    x = rng.uniform(-2, 2, size=(64, 2))
    y = 1.5 * x[:, 0] * x[:, 1] - np.sin(x[:, 1])
    settings = pm.PySRSettings(warmup=False)
    first = pm.run_pysr(x, y, ["v1", "v2"], timeout_in_seconds=SAFETY_LIMIT_S, niterations=1, settings=settings)
    assert first["error"] is None                                        # compiled: the limit below is spent on the search
    # Enough iterations to take far longer than the upper bound, few enough that this test fails after hours at most, and
    # does not hang, should PySR ignore the limit. The upper bound is wide, so that a busy machine does not fail it.
    out = pm.run_pysr(x, y, ["v1", "v2"], timeout_in_seconds=5, niterations=20_000, settings=settings)
    assert out["error"] is None and out["expression"] and out["equations"]
    assert 5 <= out["wall_s"] < 300


@needs_julia
def test_real_search_never_builds_sympy(monkeypatch):
    """PySR turns every hall-of-fame entry into sympy at the end of fit; on 2026-09-29 a 25-deep tanh/sinh chain held
    one fit there for more than 8 hours. The hybrid's search must finish without calling that conversion at all."""
    import pysr.export

    def refuse(*args, **kwargs):
        raise AssertionError("the hybrid's PySR must not convert its hall of fame to sympy")

    monkeypatch.setattr(pysr.export, "pysr2sympy", refuse)
    rng = np.random.default_rng(1)
    x = rng.uniform(-2, 2, size=(48, 1))
    y = np.tanh(np.sinh(np.tanh(np.sinh(0.3 * x[:, 0]))))
    out = pm.run_pysr(x, y, ["v1"], timeout_in_seconds=SAFETY_LIMIT_S, niterations=5, settings=pm.PySRSettings(warmup=False))
    assert out["error"] is None and out["expression"] and len(out["equations"]) > 1


@needs_julia
def test_dropping_the_exports_leaves_the_search_unchanged():
    """A deterministic search (serial, fixed seed) with and without the exports: the same hall of fame and pick."""
    from pysr.expression_specs import ExpressionSpec

    rng = np.random.default_rng(2)
    x = rng.uniform(-2, 2, size=(40, 2))
    y = 1.5 * x[:, 0] * x[:, 1] - np.sin(x[:, 1])
    runs = []
    for spec in (None, ExpressionSpec()):
        extra = {"parallelism": "serial", "deterministic": True, "random_state": 0, **({"expression_spec": spec} if spec else {})}
        runs.append(pm.run_pysr(x, y, ["v1", "v2"], timeout_in_seconds=SAFETY_LIMIT_S, niterations=3,
                                settings=pm.PySRSettings(warmup=False, extra=extra)))
    assert runs[0]["error"] is None and runs[1]["error"] is None
    assert runs[0]["expression"] == runs[1]["expression"] and runs[0]["equations"] == runs[1]["equations"]
