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
from flash_ansr.refine import fit_effort
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.paths import get_path

if "fork" not in multiprocessing.get_all_start_methods():  # pragma: no cover
    pytest.skip("the worker pools need the 'fork' start method", allow_module_level=True)

LINE = ["+", "3.0", "*", "2.0", "x1"]
WAVE = ["*", "2.0", "sin", "+", "*", "1.5", "x1", "0.5"]
WAVES = ["+", *WAVE, "+", "*", "0.5", "sin", "+", "*", "3.5", "x1", "0.25", "*", "1.5", "cos", "*", "0.5", "x1"]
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


def _note_the_length(payload: dict[str, Any]) -> Any:
    with open(os.environ["BEGUN"], "a") as handle:
        handle.write(f"{len(payload['expression'])}\n")
    time.sleep(0.05)
    return _REAL_WORKER(payload)


@pytest.mark.parametrize("pool", POOLS)
def test_the_longest_candidates_are_handed_out_first_each_on_its_own(estimator, monkeypatch, tmp_path, pool):  # type: ignore[no-untyped-def]
    """The two waves come last in the draw and have the most tokens and constants: both workers begin with one of them.
    The lines, which travel in pairs, come back in the order they were drawn."""
    X, y = wave_data()
    begun = tmp_path / "begun"
    monkeypatch.setenv("BEGUN", str(begun))
    monkeypatch.setattr(harness, "_refine_candidate_worker", _note_the_length)
    nsr = estimator([LINE] * 40 + [WAVES] * 2, 2, pool, constant_ladder=False)
    begun.write_text("")   # without the fit that warms the engine before the persistent pool is forked
    result = nsr.fit(X, y, seed=0)
    lengths = [int(line) for line in begun.read_text().split()]
    assert len(lengths) == 42
    assert min(lengths[:2]) > max(lengths[2:]), "a line was begun before a wave"
    lines = [c.log_prob for c in result.candidates if c.log_prob > -40]
    assert lines == [-float(i) for i in range(40)] and len(result.candidates) == 42


def test_which_candidates_travel_together() -> None:
    """Every job once and the efforts falling. A long fit travels alone, short ones together: up to the effort of a group
    and to a quarter of a worker's share. With large data all travel together up to that quarter, in few groups."""
    def order(lengths: list[int], n_workers: int, **data: Any) -> list[list[int]]:
        groups = harness._hand_out_order([{"expression": ["x1"] * n, "constant_count": 1, **data} for n in lengths], n_workers)
        assert sorted(index for group in groups for index in group) == list(range(len(lengths)))
        efforts = [[fit_effort(lengths[index], 1) for index in group] for group in groups]
        assert sum(efforts, []) == sorted(sum(efforts, []), reverse=True)
        return efforts

    lengths = [10] * 100 + [400] * 3 + [25] * 57
    work = sum(fit_effort(length, 1) for length in lengths)
    small, large = {"X": np.zeros((100, 10))}, {"X": np.zeros((20000, 10))}
    for n_workers in (1, 4, 16):
        quarter = work / (4 * n_workers)
        for data, most in (({}, min(quarter, harness._GROUP_EFFORT)), (small, min(quarter, harness._GROUP_EFFORT)), (large, quarter)):
            efforts = order(lengths, n_workers, **data)
            together = [sum(group) for group in efforts if len(group) > 1]
            assert most - 100 < max(together) <= most, "a group is as large as it may be"
        assert len(efforts) <= 8 * n_workers + 1, "large data are sent too often"
    assert [len(group) for group in order(lengths, 4, **small)[:3]] == [1, 1, 1], "a long fit has company"
    assert max(order([10] * 15, 2), key=len) == [40], "few jobs are spread over the workers"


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
    assert fitted.stat().st_size < 20, "27 candidates travel in other groups than the one that fails"
