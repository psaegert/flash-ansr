"""The workers that fit the candidates of one problem: whichever finishes first, and whoever calculates a start of a fit,
a seeded fit gives one result, bit for bit.

The candidates are fixed expressions (the oracle's serialization of each), fitted through the unchanged pipeline on a
model with random weights that is never consulted for them.
"""
from __future__ import annotations

import dataclasses
import multiprocessing
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable, Iterator

import numpy as np
import pytest
import torch
from simplipy import SimpliPyEngine

import flash_ansr._start_board as start_board
import flash_ansr.flash_ansr as harness
from flash_ansr import FlashANSR, OracleConfig
from flash_ansr._start_board import StartBoard, open_board
from flash_ansr.estimator_config import ComputeConfig
from flash_ansr.model.flash_ansr_model import FlashANSRModel
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.oracle import oracle_beams
from flash_ansr.refine import ConvergenceError, Refiner, fit_effort
from flash_ansr.utils.cpus import available_cores
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.paths import get_path

if "fork" not in multiprocessing.get_all_start_methods():  # pragma: no cover
    pytest.skip("the worker pools need the 'fork' start method", allow_module_level=True)

LINE = ["+", "3.0", "*", "2.0", "x1"]
WAVE = ["*", "2.0", "sin", "+", "*", "1.5", "x1", "0.5"]
WAVES = ["+", *WAVE, "+", "*", "0.5", "sin", "+", "*", "3.5", "x1", "0.25", "*", "1.5", "cos", "*", "0.5", "x1"]
GROWTH = ["+", "*", "2.0", "exp", "*", "0.5", "x1", "3.0"]
POOLS = ("per call", "persistent")


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("base", install=True)


@pytest.fixture(scope="module")
def parts(engine: SimpliPyEngine) -> dict[str, Any]:
    config = load_config(get_path("configs", "test", "model.yaml"))
    config["encoder_error_bars"] = True
    torch.manual_seed(0)
    return {"simplipy_engine": engine, "flash_ansr_model": FlashANSRModel.from_config(config).eval(),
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


# --- single starts calculated by other workers ----------------------------------------------------------------------

_REAL_START = Refiner._fit_start
_REAL_CALCULATE = StartBoard._calculate


def _bits(value: Any) -> Any:
    """``value`` as something two results can be compared by, exact for every float."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _bits({f.name: getattr(value, f.name) for f in dataclasses.fields(value)})
    if isinstance(value, dict):
        return [(key, _bits(item)) for key, item in sorted(value.items())]
    if isinstance(value, (list, tuple)):
        return [_bits(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return struct.pack("<d", value)
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    return repr(value)


def _table(nsr: FlashANSR, X: np.ndarray, y: np.ndarray, **fit: Any) -> Any:
    """Every number of a fit: the candidates in their order, the ledger, and of each candidate every start's constants,
    covariance and loss."""
    fits: set[str] = set()   # they arrive as they finish, and once more where a broken pool's batch is repeated
    append = nsr._append_result_entries

    def keep(entries: list, payload: dict[str, Any], input_dim: int) -> None:
        fits.add(repr(_bits([payload["expression"], payload["log_prob"], payload["fits"]])))
        append(entries, payload, input_dim)

    nsr._append_result_entries = keep  # type: ignore[method-assign]
    result = nsr.fit(X, y, seed=0, **fit)
    assert result.candidates and fits, "vacuous: nothing was fitted"
    return _bits([result.candidates, result.ledger]), fits


class _Trace:
    """Notes that worker processes leave in one file, a line each."""

    def __init__(self, path: Any) -> None:
        self.path = str(path)
        self.clear()

    def clear(self) -> None:
        open(self.path, "w").close()

    def note(self, what: str) -> None:
        with open(self.path, "a") as handle:
            handle.write(f"{what} {os.getpid()}\n")

    def pids(self, what: str) -> list[int]:
        with open(self.path) as handle:
            return [int(line.split()[1]) for line in handle if line.split()[0] == what]


@pytest.fixture
def trace(monkeypatch: Any, tmp_path: Any) -> _Trace:
    """Every start takes a few milliseconds, those of a formula with many constants longer, so that idle workers find some
    of them open. Each is noted with its process, as ``start`` and, where another worker's fit is helped, as ``shared``
    too."""
    trace = _Trace(tmp_path / "trace")

    def fit_start(*args: Any) -> Any:
        trace.note("start")
        time.sleep(0.05 if len(args[-1]) > 4 else 0.01)
        return _REAL_START(*args)

    def calculate(self: StartBoard, *args: Any) -> None:
        trace.note("shared")
        _REAL_CALCULATE(self, *args)

    monkeypatch.setattr(Refiner, "_fit_start", staticmethod(fit_start))
    monkeypatch.setattr(StartBoard, "_calculate", calculate)
    return trace


def _nameless_files() -> list[str]:
    """The files without a name that this process has open, as the system shows them (empty where it does not)."""
    if not os.path.isdir("/proc/self/fd"):
        return []
    targets = []
    for number in os.listdir("/proc/self/fd"):
        try:
            targets.append(os.readlink(f"/proc/self/fd/{number}"))
        except FileNotFoundError:   # the one that listed the folder
            pass
    return sorted(target for target in targets if target.endswith("(deleted)"))


@pytest.fixture(autouse=True)
def nothing_is_left() -> Iterator[None]:
    """After each test: no worker process, no nameless file and no new name in the shared memory."""
    memory = "/dev/shm"
    names, files = set(os.listdir(memory)) if os.path.isdir(memory) else set(), _nameless_files()
    yield
    assert multiprocessing.active_children() == []
    assert _nameless_files() == files
    left = set(os.listdir(memory)) - names if os.path.isdir(memory) else set()
    assert not [name for name in left if name.startswith("tmp")]


LAWS = [WAVES, LINE, WAVE, GROWTH, LINE]


@pytest.mark.parametrize("workers", [1, 3, max(4, available_cores())])
@pytest.mark.parametrize("pool", POOLS)
def test_sharing_starts_changes_no_bit(estimator, trace, pool, workers):  # type: ignore[no-untyped-def]
    X, y = wave_data()
    tables, starts, shared = [], [], []
    for n, compute in [(0, {}), (workers, {"share_starts": False}), (workers, {})]:
        nsr = estimator(LAWS, n, pool, compute)
        trace.clear()
        tables.append(_table(nsr, X, y))
        starts.append(len(trace.pids("start")))
        shared.append(len(trace.pids("shared")))
    assert shared[:2] == [0, 0], "share_starts=False must share nothing"
    assert bool(shared[2]) == (workers > 1), "vacuous: no start was shared"
    assert tables[1] == tables[0]
    assert tables[2] == tables[0]
    assert starts == [starts[0]] * 3, "every start is calculated once: a shared one that came back is not repeated"


@pytest.mark.parametrize("pool", POOLS)
@pytest.mark.parametrize("bars", [None, 0.1, "each"])
def test_error_bars_and_pruning_change_no_bit(estimator, trace, pool, bars):  # type: ignore[no-untyped-def]
    X, y = wave_data()
    y_err = np.linspace(0.02, 0.2, len(y)) if bars == "each" else bars
    options = {"prune_constant_budget": 1, "n_restarts": 12, "p0_noise": "cauchy", "p0_noise_kwargs": None}
    shared = _table(estimator([GROWTH, WAVE, LINE], 3, pool, **options), X, y, y_err=y_err)
    assert trace.pids("shared"), "vacuous: no start was shared"
    assert shared == _table(estimator([GROWTH, WAVE, LINE], 0, **options), X, y, y_err=y_err)


@pytest.mark.parametrize("pool", POOLS)
def test_every_worker_fits_a_long_candidate_at_once(estimator, trace, pool):  # type: ignore[no-untyped-def]
    X, y = wave_data()
    shared = _table(estimator([WAVES] * 3, 3, pool), X, y)
    assert shared == _table(estimator([WAVES] * 3, 0), X, y)


def test_one_pool_serves_several_fits(estimator, trace):  # type: ignore[no-untyped-def]
    """The helpers of one fit are gone when the next one begins: each fit finds all workers, and its own data."""
    X, y = wave_data()
    problems = [(X, y), (X[:25], 3.0 * y[:25]), (X, y ** 2)]
    nsr, serial = estimator(LAWS, 3, "persistent"), estimator(LAWS, 0)
    for problem in problems:
        trace.clear()
        assert _table(nsr, *problem) == _table(serial, *problem)
        assert trace.pids("shared"), "vacuous: no start was shared"


def test_in_overlap_mode_the_starts_of_a_single_candidate_are_shared(estimator, trace):  # type: ignore[no-untyped-def]
    X, y = wave_data()
    nsr = estimator([WAVES], 3, "persistent")
    nsr._overlap_mode = True
    trace.clear()
    shared = _table(nsr, X, y)
    assert trace.pids("shared"), "vacuous: no start was shared"
    assert os.getpid() not in trace.pids("start"), "a start ran in the main process"
    assert shared == _table(estimator([WAVES], 0), X, y)


def test_jobs_of_another_thread_do_not_wait_for_the_end_of_the_fits(estimator, trace, monkeypatch):  # type: ignore[no-untyped-def]
    """The helpers leave after a turn and come back behind the jobs that arrived meanwhile: in overlap mode the next
    problem's draws are simplified on the pool while the starts of this one are shared."""
    monkeypatch.setattr(start_board, "TURN", 0.0)   # before the workers are forked: a turn is one look at the board
    X, y = wave_data()
    nsr = estimator([WAVES], 3, "persistent")
    nsr._overlap_mode = True
    trace.clear()
    fit = threading.Thread(target=nsr.fit, args=(X, y), kwargs={"seed": 0})
    fit.start()
    while not trace.pids("shared"):
        assert fit.is_alive(), "vacuous: no start was shared"
        time.sleep(0.001)
    nsr._refine_pool.submit(trace.note, "other").result()
    fit.join()
    with open(trace.path) as handle:
        after = handle.read().partition("other")[2]
    assert after.count("start") > 8, "the job waited until the fits were through"
    assert after.count("shared") > 3, "nobody came back after a turn"


@pytest.mark.parametrize("pool", POOLS)
def test_of_two_equal_losses_the_earlier_start_wins(estimator, trace, monkeypatch, pool):  # type: ignore[no-untyped-def]
    slow_start = Refiner._fit_start

    def coarse(*args: Any) -> Any:
        constants, covariance, loss = slow_start(*args)
        return constants, covariance, float(np.round(loss, 1))

    monkeypatch.setattr(Refiner, "_fit_start", staticmethod(coarse))
    X, y = wave_data()
    serial = estimator([WAVES, WAVE], 0)
    kept: list[Any] = []
    append = serial._append_result_entries
    serial._append_result_entries = lambda entries, payload, n: (kept.append(payload["fits"]), append(entries, payload, n))
    table = _table(serial, X, y)
    assert any(len({f[2] for f in fits}) < len({f[0].tobytes() for f in fits}) for fits in kept), "vacuous: no tie"
    assert _table(estimator([WAVES, WAVE], 3, pool), X, y) == table
    assert trace.pids("shared"), "vacuous: no start was shared"


@pytest.mark.parametrize("numpy_errors", ["raise", "warn"])
@pytest.mark.parametrize("pool", POOLS)
def test_floating_point_errors_are_met_as_in_one_process(estimator, trace, pool, numpy_errors):  # type: ignore[no-untyped-def]
    """Starts of the growth law overflow in the residual. A worker that calculates one for another has the owner's
    ``numpy_errors``; an exception there is the owner's to meet."""
    X, y = wave_data()

    def outcome(nsr: FlashANSR) -> Any:
        try:
            return _table(nsr, 40.0 * X, y)
        except FloatingPointError as error:
            return repr(error)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        laws = [GROWTH, WAVES, LINE]
        serial = outcome(estimator(laws, 0, numpy_errors=numpy_errors))
        shared = outcome(estimator(laws, 3, pool, numpy_errors=numpy_errors))
    assert isinstance(serial, str) == (numpy_errors == "raise"), "vacuous: no overflow"
    assert shared == serial


@pytest.mark.parametrize("error", [ConvergenceError, NameError])
@pytest.mark.parametrize("pool", POOLS)
def test_starts_that_raise(estimator, trace, monkeypatch, pool, error):  # type: ignore[no-untyped-def]
    """A start whose optimizer fails goes back under its number like any other. A formula with a name the engine does
    not define raises NameError at its first call: that is the owner's to meet, and the candidate is dropped."""
    optimize = Refiner._fit

    def fail(function: Any, data: Any, p0: np.ndarray) -> Any:
        if p0[0] < 0 if error is ConvergenceError else len(p0) == 8:
            trace.note("failed")
            raise error("planted")
        return optimize(function, data, p0)

    monkeypatch.setattr(Refiner, "_fit", staticmethod(fail))
    X, y = wave_data()
    serial = estimator(LAWS, 0)
    table = _table(serial, X, y)
    assert trace.pids("failed"), "vacuous: no start failed"
    assert (0.0 in [c.log_prob for c in serial.result_.candidates]) == (error is ConvergenceError)
    trace.clear()
    assert _table(estimator(LAWS, 3, pool), X, y) == table
    assert trace.pids("shared"), "vacuous: no start was shared"


# --- workers that end in the middle of a borrowed start -----------------------------------------------------------------

def _in_the_first_shared_start(monkeypatch: Any, path: Any, act: Callable[[Callable[[], Any]], Any]) -> None:
    """The first start that a worker calculates for another goes through ``act(calculate)``."""
    calculate_start, slow_start = StartBoard._calculate, Refiner._fit_start
    helping = []

    def calculate(self: StartBoard, *args: Any) -> None:
        helping.append(True)
        try:
            calculate_start(self, *args)
        finally:
            helping.clear()

    def fit_start(*args: Any) -> Any:
        if helping:
            try:
                os.close(os.open(path, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                pass
            else:
                return act(lambda: slow_start(*args))
        return slow_start(*args)

    monkeypatch.setattr(StartBoard, "_calculate", calculate)
    monkeypatch.setattr(Refiner, "_fit_start", staticmethod(fit_start))


@pytest.mark.parametrize("pool", POOLS)
def test_a_worker_killed_in_a_borrowed_start(estimator, trace, monkeypatch, tmp_path, pool):  # type: ignore[no-untyped-def]
    """The pool breaks as with any dead worker: the persistent one is replaced by a pool for this call, which repeats the
    batch, and the pool of one call reports it."""
    X, y = wave_data()
    serial = _table(estimator(LAWS, 0), X, y)
    _in_the_first_shared_start(monkeypatch, tmp_path / "killed", lambda start: os.kill(os.getpid(), signal.SIGKILL))
    nsr = estimator(LAWS, 3, pool)
    if pool == "persistent":
        with pytest.warns(UserWarning, match="Persistent refine pool broke"):
            assert _table(nsr, X, y) == serial
    else:
        with pytest.raises(BrokenProcessPool):
            _table(nsr, X, y)
    assert (tmp_path / "killed").exists(), "vacuous: no start was shared"


def test_the_helpers_queue_behind_the_candidates(estimator, monkeypatch):  # type: ignore[no-untyped-def]
    """No candidate waits for the turn of a helper."""
    submit, submitted = harness.ProcessPoolExecutor.submit, []

    def note(self: Any, function: Callable[..., Any], *args: Any) -> Any:
        submitted.append(function.__name__)
        return submit(self, function, *args)

    monkeypatch.setattr(harness.ProcessPoolExecutor, "submit", note)
    X, y = wave_data()
    estimator(LAWS, 3).fit(X, y, seed=0)
    helpers = submitted.index("_help_with_starts")
    assert set(submitted[:helpers]) == {"_work_through"} and set(submitted[helpers:]) == {"_help_with_starts"}
    assert len(submitted) >= helpers + 3, "one helper for each worker"


def test_a_time_limit_that_runs_out_as_a_call_ends(estimator, monkeypatch):  # type: ignore[no-untyped-def]
    """The exception comes right before the call gives its lock back, so the helpers don't see the end of the call. They
    leave after their turn all the same, and the next fit is shared as ever."""
    X, y = wave_data()
    serial = _table(estimator(LAWS, 0), X, y)
    nsr = estimator(LAWS, 3, "persistent")
    unlock, submit, main, over, queued = start_board._unlock, nsr._refine_pool.submit, os.getpid(), [], []

    def give_back(file: Any, *args: Any) -> None:
        if not over and os.getpid() == main:
            over.append(True)
            raise TimeoutError("the time is over")
        unlock(file, *args)

    def note(function: Callable[..., Any], *args: Any) -> Any:
        queued.append(submit(function, *args))
        return queued[-1]

    monkeypatch.setattr(start_board, "_unlock", give_back)
    monkeypatch.setattr(nsr._refine_pool, "submit", note)
    with pytest.raises(TimeoutError, match="the time is over"):
        nsr.fit(X, y, seed=0)
    time.sleep(4 * start_board.TURN)
    assert all(future.done() for future in queued), "a helper still looks for work"
    assert _table(nsr, X, y) == serial


@pytest.mark.parametrize("signum, error", [(signal.SIGTERM, SystemExit), (signal.SIGINT, KeyboardInterrupt)])
@pytest.mark.parametrize("pool", POOLS)
def test_a_signal_that_ends_the_help(estimator, trace, monkeypatch, tmp_path, pool, signum, error):  # type: ignore[no-untyped-def]
    """A signal reaches a worker inside a borrowed start, and the handler it inherited raises: once, and the fits go on."""
    X, y = wave_data()
    serial = _table(estimator(LAWS, 0), X, y)
    handled = _Trace(tmp_path / "handled")

    def on_signal(number: int, frame: Any) -> None:
        handled.note("signal")
        raise error()

    _in_the_first_shared_start(monkeypatch, tmp_path / "told", lambda calculate: os.kill(os.getpid(), signum))
    previous = signal.signal(signum, on_signal)
    try:
        nsr = estimator(LAWS, 3, pool)
        with pytest.warns(UserWarning, match=f"stopped helping.*{error.__name__}"):
            assert _table(nsr, X, y) == serial
            nsr.close()
    finally:
        signal.signal(signum, previous)
    assert len(handled.pids("signal")) == 1


def test_a_time_limit_that_runs_out_while_the_board_is_made(estimator, monkeypatch):  # type: ignore[no-untyped-def]
    """The TimeoutError of an alarm's handler ends the fit, although a system without room raises an OSError there, too."""
    X, y = wave_data()
    nsr = estimator(LAWS, 3)

    def stop(signum: int, frame: Any) -> None:
        raise TimeoutError("the time is over")

    make_file = tempfile.TemporaryFile
    monkeypatch.setattr(tempfile, "TemporaryFile", lambda **kwargs: (os.kill(os.getpid(), signal.SIGALRM), make_file(**kwargs))[1])
    previous = signal.signal(signal.SIGALRM, stop)
    try:
        with pytest.raises(TimeoutError, match="the time is over"):
            nsr.fit(X, y, seed=0)
    finally:
        signal.signal(signal.SIGALRM, previous)


# --- where starts cannot be shared --------------------------------------------------------------------------------------

def _no_locks(*args: Any, **kwargs: Any) -> None:
    raise OSError(37, "No locks available")


@pytest.mark.parametrize("missing", ["fcntl", "locks", "files"])
@pytest.mark.parametrize("pool", POOLS)
def test_without_file_locks_every_worker_calculates_its_own_starts(estimator, trace, monkeypatch, pool, missing):  # type: ignore[no-untyped-def]
    X, y = wave_data()
    serial = _table(estimator(LAWS, 0), X, y)
    if missing == "fcntl":
        monkeypatch.setattr(start_board, "fcntl", None)
    elif missing == "locks":
        monkeypatch.setattr(start_board.fcntl, "lockf", _no_locks)
    else:
        monkeypatch.setattr(start_board.tempfile, "TemporaryFile", _no_locks)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _table(estimator(LAWS, 3, pool), X, y) == serial
    assert not trace.pids("shared")


@pytest.mark.parametrize("where", ["the main process", "a worker that joins", "a worker at its fits"])
@pytest.mark.parametrize("pool", POOLS)
def test_locks_that_fail_after_the_board_is_made(estimator, trace, monkeypatch, pool, where):  # type: ignore[no-untyped-def]
    """The system gives locks while the board is made, and none later in one place. Each worker then fits its own starts."""
    X, y = wave_data()
    serial = _table(estimator(LAWS, 0), X, y)
    lock, make_board, main, made = start_board.fcntl.lockf, harness.open_board, os.getpid(), []

    def board(*args: Any) -> Any:
        made.append(make_board(*args))
        return made[-1]

    def lockf(*args: Any) -> None:
        here = ("the main process" if os.getpid() == main else
                "a worker that joins" if start_board._joined is None else "a worker at its fits")
        return _no_locks() if made and here == where else lock(*args)

    monkeypatch.setattr(harness, "open_board", board)
    monkeypatch.setattr(start_board.fcntl, "lockf", lockf)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _table(estimator(LAWS, 3, pool), X, y) == serial
    assert made[0] is not None, "vacuous: no board was made"
    assert not trace.pids("shared")


def test_the_package_loads_without_fcntl():  # type: ignore[no-untyped-def]
    code = ("import sys; sys.modules['fcntl'] = None\n"
            "from flash_ansr import FlashANSR\n"
            "from flash_ansr._start_board import open_board\n"
            "assert open_board(4, 8) is None")
    subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True, timeout=300)


def test_where_processes_cannot_fork_the_fit_is_serial(estimator, trace, monkeypatch):  # type: ignore[no-untyped-def]
    X, y = wave_data()
    serial = _table(estimator(LAWS, 0), X, y)
    monkeypatch.setattr(harness.mp, "get_all_start_methods", lambda: ["spawn"])
    with pytest.warns(UserWarning, match="requires the 'fork' start method"):
        assert _table(estimator(LAWS, 3), X, y) == serial
    assert set(trace.pids("start")) == {os.getpid()}


def test_the_setting(estimator):  # type: ignore[no-untyped-def]
    assert ComputeConfig().share_starts is True
    assert ComputeConfig.from_mapping({"share_starts": False}).as_dict()["share_starts"] is False
    assert open_board(1, 8) is None and open_board(4, 1) is None, "nobody to share with, or nothing to share"
