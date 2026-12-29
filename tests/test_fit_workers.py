"""The workers that fit the candidates of one problem: whichever finishes first, a seeded fit gives one result.

The candidates are fixed expressions (the oracle's serialization of each), fitted through the unchanged pipeline on a
model with random weights that is never consulted for them.
"""
from __future__ import annotations

import multiprocessing
import os
import time
from typing import Any, Iterator

import numpy as np
import pytest
import torch
from simplipy import SimpliPyEngine

import flash_ansr.flash_ansr as harness
from flash_ansr import FlashANSR, OracleConfig
from flash_ansr.model.flash_ansr_model import FlashANSRModel
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.oracle import oracle_beams
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.paths import get_path

if "fork" not in multiprocessing.get_all_start_methods():  # pragma: no cover
    pytest.skip("the worker pools need the 'fork' start method", allow_module_level=True)

LINE = ["+", "3.0", "*", "2.0", "x1"]
WAVE = ["*", "2.0", "sin", "+", "*", "1.5", "x1", "0.5"]
POOLS = ("per call", "persistent")


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("base", install=True)


@pytest.fixture(scope="module")
def parts(engine: SimpliPyEngine) -> dict[str, Any]:
    torch.manual_seed(0)
    return {"simplipy_engine": engine,
            "flash_ansr_model": FlashANSRModel.from_config(load_config(get_path("configs", "test", "model.yaml"))).eval(),
            "tokenizer": Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))}


@pytest.fixture
def estimator(parts: dict[str, Any]) -> Iterator[Any]:
    """``make(laws, workers, pool)``: an estimator whose candidates are exactly ``laws``, one beam per law, told apart by
    their log-probabilities. Its pool is closed at the end of the test."""
    made: list[FlashANSR] = []

    def make(laws: list[list[str]], workers: int, pool: str = "per call", compute: dict[str, Any] | None = None,
             **refine: Any) -> FlashANSR:
        nsr = FlashANSR(**parts, generation_config=OracleConfig(expression=laws[0]), refine=refine,
                        compute={"workers": workers, **(compute or {})})
        drawn = [oracle_beams(law, engine=parts["simplipy_engine"], tokenizer=parts["tokenizer"]) for law in laws]
        beams = [[item for d in drawn for item in d[k]] for k in range(4)]
        beams[1] = [-float(i) for i in range(len(laws))]
        nsr._sample = lambda *args, **kwargs: tuple(beams)  # type: ignore[method-assign]
        if pool == "persistent":
            nsr._enable_persistent_refine_pool(target_device="cpu")
            assert workers < 2 or nsr._refine_pool is not None, "vacuous: the persistent pool must be up"
        made.append(nsr)
        return nsr

    yield make
    for nsr in made:
        nsr.close()


def wave_data(n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    x = np.linspace(0.2, 4.0, n)
    return x.reshape(-1, 1), 2.0 * np.sin(1.5 * x + 0.5) + 0.05 * rng.standard_normal(n)


# --- the order of the results ----------------------------------------------------------------------------------------

_REAL_WORKER = harness._refine_candidate_worker


def _first_comes_last(payload: dict[str, Any]) -> Any:
    """The candidate worker, which holds the first candidate back until the others are through."""
    if payload["log_prob"] == 0.0:
        time.sleep(0.5)
    return _REAL_WORKER(payload)


@pytest.mark.parametrize("pool", POOLS)
def test_candidates_that_tie_keep_the_order_they_were_drawn_in(estimator, monkeypatch, pool):  # type: ignore[no-untyped-def]
    """Three draws of one expression tie in every ranking key. Their order is the order of the draws, not the order in
    which their fits finish."""
    X, y = wave_data()
    monkeypatch.setattr(harness, "_refine_candidate_worker", _first_comes_last)
    result = estimator([LINE, LINE, LINE], 3, pool).fit(X, y, seed=0)
    drawn = [c for c in result.candidates if not c.spelling]
    assert len(drawn) == 3 and len({(c.score, tuple(c.expression)) for c in drawn}) == 1, "vacuous: they must tie"
    assert [c.log_prob for c in drawn] == [0.0, -1.0, -2.0]


def _fail(payload: dict[str, Any]) -> Any:
    if payload["log_prob"] == 0.0:
        raise RuntimeError("this candidate cannot be fitted")
    time.sleep(0.2)
    with open(os.environ["FITTED"], "a") as handle:
        handle.write("x")
    return _REAL_WORKER(payload)


@pytest.mark.parametrize("pool", POOLS)
def test_an_error_reaches_the_caller_and_stops_what_has_not_begun(estimator, monkeypatch, tmp_path, pool):  # type: ignore[no-untyped-def]
    X, y = wave_data()
    fitted = tmp_path / "fitted"
    fitted.touch()
    monkeypatch.setenv("FITTED", str(fitted))
    monkeypatch.setattr(harness, "_refine_candidate_worker", _fail)
    nsr = estimator([LINE] * 30, 2, pool)
    with pytest.raises(RuntimeError, match="cannot be fitted"):
        nsr.fit(X, y, seed=0)
    nsr.close()
    assert fitted.stat().st_size < 29
