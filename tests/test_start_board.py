"""The board on which the workers of a pool share single starts (:mod:`flash_ansr._start_board`), without a pool: this
process owns the offers, and forked children calculate starts for it."""
from __future__ import annotations

import multiprocessing
import os
import pickle
import signal
import tempfile
import time
import tracemalloc
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import numpy as np
import pytest
from simplipy import SimpliPyEngine

import flash_ansr._start_board as start_board
import flash_ansr.refine as refine
from flash_ansr._start_board import StartBoard, open_board
from flash_ansr.estimator_config import REFINER_METHODS
from flash_ansr.refine import Refiner

pytest.importorskip("fcntl", reason="starts are shared only where files can be locked")
_CONTEXT = multiprocessing.get_context("fork")
STARTS = [np.array([float(number), 0.5]) for number in range(6)]


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("base", install=True)


@pytest.fixture
def deadline() -> Iterator[None]:
    """A wait that never ends fails the test instead of holding up the suite."""
    def stop(signum: int, frame: Any) -> None:
        raise TimeoutError("a worker waits for something that never comes")

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(60)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


@pytest.fixture
def board(deadline: None, monkeypatch: Any) -> Iterator[StartBoard]:
    """A board of three workers; this process is the first of them."""
    monkeypatch.setattr(start_board, "_joined", None)
    made = open_board(3, len(STARTS))
    assert made is not None
    made.join()
    yield made
    for child in multiprocessing.active_children():
        child.kill()
        child.join()
    made.close()


def _helper(board: StartBoard, call: int, outcome: Callable[[Any, np.ndarray], Any]) -> Any:
    """A child that helps with ``call`` and calculates ``outcome(job, start)``."""
    def run() -> None:
        signal.alarm(0)
        board.join()
        while board.help(call, lambda job: lambda start: outcome(job, start)):
            pass

    child = _CONTEXT.Process(target=run)
    child.start()
    return child


def _number_and_process(job: Any, start: np.ndarray) -> tuple[Any, int, int]:
    return job, int(start[0]), os.getpid()


def _wait_for(condition: Callable[[], Any]) -> None:
    while not condition():
        time.sleep(0.001)


def _offer(board: StartBoard, job: Any = "job", effort: float = start_board.LEAST_EFFORT) -> Any:
    return board.offer(lambda: job, STARTS, effort=effort, room=4096)


def _taken(board: StartBoard) -> int:
    return len(STARTS) - int(board._table[board._seat]["open"].sum())


def test_outcomes_come_back_under_their_number(board):  # type: ignore[no-untyped-def]
    with board.call() as call:
        child = _helper(board, call, _number_and_process)
        for job in ("one", "two"):
            with _offer(board, job) as outcome:
                _wait_for(lambda: _taken(board) == len(STARTS))
                assert [outcome(number) for number in range(len(STARTS))] == [(job, number, child.pid) for number in range(len(STARTS))]
            assert os.fstat(board._files[0].fileno()).st_size == 0, "the memory of an offer is given back with its fit"
    child.join(10)
    assert child.exitcode == 0, "a helper leaves when the call ends"


def test_the_owner_waits_for_a_start_in_work_and_calculates_the_ones_nobody_took(board):  # type: ignore[no-untyped-def]
    def slow(job: Any, start: np.ndarray) -> Any:
        time.sleep(0.3)
        return _number_and_process(job, start)

    with board.call() as call, _offer(board) as outcome:
        child = _helper(board, call, slow)
        _wait_for(lambda: _taken(board) == 1)
        assert [outcome(number) for number in range(5)] == [None] * 5
        assert outcome(5) == ("job", 5, child.pid), "the last start is taken first"
    child.join(10)


def test_a_start_whose_worker_dies_is_the_owners(board):  # type: ignore[no-untyped-def]
    """Neither the wait for it nor a later offer is held up."""
    with board.call() as call:
        with _offer(board) as outcome:
            child = _helper(board, call, lambda job, start: time.sleep(600))
            _wait_for(lambda: _taken(board) == 1)
            os.kill(child.pid, signal.SIGKILL)
            assert [outcome(number) for number in range(len(STARTS))] == [None] * len(STARTS)
        child.join(10)
        with _offer(board, "next") as outcome:
            child = _helper(board, call, _number_and_process)
            _wait_for(lambda: _taken(board) == len(STARTS))
            assert [outcome(number)[:2] for number in range(len(STARTS))] == [("next", number) for number in range(len(STARTS))]
    child.join(10)


def test_an_exception_at_another_worker_is_left_to_the_owner(board):  # type: ignore[no-untyped-def]
    def fail(job: Any, start: np.ndarray) -> Any:
        if start[0] % 2:
            raise FloatingPointError("overflow")
        return _number_and_process(job, start)

    with board.call() as call, _offer(board) as outcome:
        child = _helper(board, call, fail)
        _wait_for(lambda: _taken(board) == len(STARTS))
        outcomes = [outcome(number) for number in range(len(STARTS))]
    assert [o is None for o in outcomes] == [False, True] * 3
    child.join(10)
    assert child.exitcode == 0


def test_another_worker_calculates_under_the_owners_numpy_errors(board):  # type: ignore[no-untyped-def]
    with board.call() as call, np.errstate(divide="print", over="raise", under="ignore", invalid="call"):
        child = _helper(board, call, lambda job, start: np.geterr())
        with _offer(board) as outcome:
            _wait_for(lambda: _taken(board) == len(STARTS))
            assert [outcome(number) for number in range(len(STARTS))] == [np.geterr()] * len(STARTS)
    child.join(10)


def test_an_outcome_without_room_is_left_to_the_owner(board):  # type: ignore[no-untyped-def]
    with board.call() as call, _offer(board) as outcome:
        child = _helper(board, call, lambda job, start: (np.zeros(10000 if start[0] == 3 else 1), int(start[0])))
        _wait_for(lambda: _taken(board) == len(STARTS))
        assert [None if o is None else o[1] for o in map(outcome, range(len(STARTS)))] == [0, 1, 2, None, 4, 5]
    child.join(10)


def test_a_fit_that_ended_early_leaves_no_start_and_holds_nobody_up(board):  # type: ignore[no-untyped-def]
    """The first fit ends with an exception while another worker is still at one of its starts. The next fit is then not
    offered, instead of waiting for that worker; the one after it is."""
    go_on = _CONTEXT.Event()

    def held(job: Any, start: np.ndarray) -> Any:
        if job == "first":
            go_on.wait()
        return _number_and_process(job, start)

    with board.call() as call:
        child = _helper(board, call, held)
        with pytest.raises(ZeroDivisionError):
            with _offer(board, "first"):
                _wait_for(lambda: _taken(board) == 1)
                raise ZeroDivisionError
        assert not board._table["open"].any()
        with _offer(board, "second") as outcome:
            assert [outcome(number) for number in range(len(STARTS))] == [None] * len(STARTS)
        go_on.set()
        shared = False
        while not shared:   # until the worker has let go of the first fit's start
            with _offer(board, "third") as outcome:
                time.sleep(0.02)
                outcomes = [outcome(number) for number in range(len(STARTS))]
            assert all(o is None or o[:2] == ("third", number) for number, o in enumerate(outcomes))
            shared = any(outcomes)
    child.join(10)


def test_a_claim_lost_in_the_middle_of_a_start(board):  # type: ignore[no-untyped-def]
    """Closing any descriptor of the file drops the process's locks on it. The owner then calculates that start as well,
    and the late outcome must not count for the start of the same number in the next offer."""
    late = _CONTEXT.Event()

    def lose(job: Any, start: np.ndarray) -> Any:
        if job == "two":
            raise ValueError("no outcome of its own")
        os.close(os.dup(board._files[0].fileno()))
        late.wait()
        return _number_and_process(job, start)

    with board.call() as call:
        child = _helper(board, call, lose)
        with _offer(board, "one") as outcome:
            _wait_for(lambda: _taken(board) == 1)
            time.sleep(0.05)
            assert [outcome(number) for number in range(len(STARTS))] == [None] * len(STARTS)
        with _offer(board, "two") as outcome:
            late.set()
            _wait_for(lambda: _taken(board) == len(STARTS))
            assert [outcome(number) for number in range(len(STARTS))] == [None] * len(STARTS)
    child.join(10)


def test_a_late_outcome_is_written_only_under_the_claim(board):  # type: ignore[no-untyped-def]
    """As above, but the worker has found the offer unchanged and is about to write when the next fit begins: that fit
    must not take the place it writes to."""
    writing, go_on = _CONTEXT.Event(), _CONTEXT.Event()
    write = start_board._write

    def held(*args: Any) -> None:
        writing.set()
        go_on.wait()
        write(*args)

    def lose(job: Any, start: np.ndarray) -> Any:
        os.close(os.dup(board._files[0].fileno()))
        start_board._write = held   # in the child only
        return _number_and_process(job, start)

    with board.call() as call:
        child = _helper(board, call, lose)
        with _offer(board, "one"):
            writing.wait()
        with _offer(board, "two") as outcome:
            assert not board._table["open"].any(), "the next fit is not shared"
            go_on.set()
            assert [outcome(number) for number in range(len(STARTS))] == [None] * len(STARTS)
    child.join(10)


def test_a_fit_that_is_through_at_once_is_not_shared(board, monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(start_board, "PATIENCE", 0.2)
    with board.call() as call:
        child = _helper(board, call, _number_and_process)
        with _offer(board):
            time.sleep(0.1)
            assert _taken(board) == 0
            _wait_for(lambda: _taken(board))
    child.join(10)


def test_a_fit_too_short_to_help_with_is_not_offered(board):  # type: ignore[no-untyped-def]
    with _offer(board, effort=start_board.LEAST_EFFORT - 1) as outcome:
        assert not board._table["open"].any()
        assert outcome(0) is None


def test_the_helpers_leave_when_the_main_process_is_gone(deadline):  # type: ignore[no-untyped-def]
    board = open_board(2, 4)
    assert board is not None
    read, write = os.pipe()

    def main() -> None:
        with board.call() as call:
            _helper(board, call, _number_and_process)
            os.write(write, b"x")
            time.sleep(600)

    child = _CONTEXT.Process(target=main)
    child.start()
    os.close(write)
    assert os.read(read, 1) == b"x"
    os.kill(child.pid, signal.SIGKILL)  # type: ignore[arg-type]
    child.join(10)
    assert os.read(read, 1) == b"", "the pipe closes with the last process that has it open: the helper"
    os.close(read)
    board.close()


@pytest.mark.parametrize("place", ["claim", "start", "outcome", "release"])
@pytest.mark.parametrize("signum, error", [(signal.SIGTERM, SystemExit), (signal.SIGINT, KeyboardInterrupt),
                                           (signal.SIGALRM, TimeoutError)])
def test_a_signal_that_ends_the_help_leaves_no_claim(board, signum, error, place):  # type: ignore[no-untyped-def]
    """The exception of a signal handler strikes a helping worker right after it has claimed a start, while it calculates,
    before it writes the outcome or before it lets go. It ends the help, and the process lives on, as a pool's worker
    does: the owner must not wait for it."""
    ended, handled = _CONTEXT.Event(), _CONTEXT.Value("i", 0)
    lock, unlock = start_board._lock, start_board._unlock

    def on_signal(number: int, frame: Any) -> None:
        handled.value += 1
        raise error()

    def run() -> None:
        signal.signal(signum, on_signal)
        board.join()
        struck: list[bool] = []

        def strike(here: bool) -> None:
            if here and not struck:
                struck.append(True)
                os.kill(os.getpid(), signum)

        claims: list[int] = []

        def striking_lock(file: Any, first: int, *args: Any, **kwargs: Any) -> bool:
            locked = lock(file, first, *args, **kwargs)
            if locked and file is board._files[0]:
                claims.append(first)
                strike(place == ("claim" if len(claims) == 1 else "outcome"))
            return locked

        def striking_unlock(file: Any, *args: Any) -> None:
            strike(place == "release" and file is board._files[0])
            unlock(file, *args)

        def calculate(start: np.ndarray) -> Any:
            strike(place == "start")
            return "job", int(start[0])

        start_board._lock, start_board._unlock = striking_lock, striking_unlock
        try:
            while board.help(call, lambda job: calculate):
                pass
        except error:
            ended.set()
        time.sleep(600)

    with board.call() as call:
        child = _CONTEXT.Process(target=run)
        child.start()
        with _offer(board) as outcome:
            _wait_for(ended.is_set)
            outcomes = [outcome(number) for number in range(len(STARTS))]
        last = ("job", len(STARTS) - 1) if place == "release" else None
        assert outcomes == [None] * (len(STARTS) - 1) + [last]
        assert handled.value == 1
        assert not lock(board._files[1], board.n_starts), "the worker has given up its place"
        assert child.is_alive()


@contextmanager
def _time_limit() -> Iterator[Callable[[], None]]:
    """A time limit as users set it: SIGALRM, whose handler raises TimeoutError. Yields what lets it run out."""
    def stop(signum: int, frame: Any) -> None:
        raise TimeoutError("the time is over")

    previous = signal.signal(signal.SIGALRM, stop)
    try:
        yield lambda: os.kill(os.getpid(), signal.SIGALRM)
    finally:
        signal.signal(signal.SIGALRM, previous)


def test_a_time_limit_that_runs_out_while_the_board_is_made(monkeypatch):  # type: ignore[no-untyped-def]
    """TimeoutError is an OSError. It reaches the caller all the same, and no file stays open."""
    make_file, made = tempfile.TemporaryFile, []

    with _time_limit() as run_out:
        def file(**kwargs: Any) -> Any:
            if len(made) == 2:
                run_out()
            made.append(make_file(**kwargs))
            return made[-1]

        monkeypatch.setattr(tempfile, "TemporaryFile", file)
        with pytest.raises(TimeoutError, match="the time is over"):
            open_board(3, len(STARTS))
    assert [opened.closed for opened in made] == [True, True]


def test_a_time_limit_that_runs_out_while_a_fit_is_offered(board):  # type: ignore[no-untyped-def]
    with _time_limit() as run_out:
        with pytest.raises(TimeoutError, match="the time is over"):
            with board.offer(run_out, STARTS, effort=start_board.LEAST_EFFORT, room=4096):
                pytest.fail("the fit goes on")
    assert not board._table["open"].any()
    with board.call() as call:   # the next fit is offered as ever
        child = _helper(board, call, _number_and_process)
        with _offer(board) as outcome:
            _wait_for(lambda: _taken(board) == len(STARTS))
            assert [outcome(number)[1] for number in range(len(STARTS))] == list(range(len(STARTS)))
    child.join(10)


def test_a_time_limit_that_runs_out_while_the_owner_waits(board):  # type: ignore[no-untyped-def]
    with board.call() as call, _time_limit():
        _helper(board, call, lambda job, start: time.sleep(600))
        with pytest.raises(TimeoutError, match="the time is over"):
            with _offer(board) as outcome:
                _wait_for(lambda: _taken(board) == 1)
                signal.setitimer(signal.ITIMER_REAL, 0.2)
                outcome(len(STARTS) - 1)


def test_the_offered_data_are_kept_once(board):  # type: ignore[no-untyped-def]
    """The pickled copy goes into the shared file, and none stays in the owner's memory during the fit."""
    data = np.random.default_rng(0).standard_normal(2 ** 20)
    tracemalloc.start()
    try:
        with _offer(board, data):
            assert os.fstat(board._files[0].fileno()).st_size > data.nbytes
            assert tracemalloc.get_traced_memory()[0] < data.nbytes / 10
    finally:
        tracemalloc.stop()


def test_a_board_without_memory_offers_nothing(board, monkeypatch):  # type: ignore[no-untyped-def]
    def full(*args: Any) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "pwrite", full)
    with _offer(board) as outcome:
        assert not board._table["open"].any()
        assert outcome(0) is None


@pytest.mark.parametrize("first_failure", ["the call", "the offer", "the outcomes"])
def test_a_system_that_gives_no_more_locks(board, monkeypatch, first_failure):  # type: ignore[no-untyped-def]
    """Whatever cannot be locked is not shared, and the owner calculates every start itself."""
    def no_locks(*args: Any) -> None:
        raise OSError(37, "No locks available")

    reached = []

    def fail_from(place: str) -> None:
        reached.append(place)
        if first_failure in reached:
            monkeypatch.setattr(start_board.fcntl, "lockf", no_locks)

    fail_from("the call")
    with board.call():
        fail_from("the offer")
        with _offer(board) as outcome:
            assert board._table["open"].any() == (first_failure == "the outcomes")
            fail_from("the outcomes")
            assert [outcome(number) for number in range(len(STARTS))] == [None] * len(STARTS)
    assert not board._table["open"].any()


# --- one start, here and elsewhere --------------------------------------------------------------------------------------

EXPRESSION = ["+", "*", "<constant>", "sin", "*", "<constant>", "x1", "/", "x2", "<constant>"]


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    X = rng.uniform(-2.0, 2.0, size=(30, 2))
    y = 1.5 * np.sin(2.0 * X[:, 0]) + X[:, 1] / 4.0 + 0.1 * rng.standard_normal(30)
    y[4] = np.nan
    return X, y


def _exact(fits: list) -> list:
    return [[(np.asarray(part).dtype.str, np.shape(part), np.asarray(part).tobytes()) for part in fit] for fit in fits]


@pytest.mark.parametrize("bars", [None, 0.3, "each"])
@pytest.mark.parametrize("method", REFINER_METHODS)
def test_a_start_is_the_same_wherever_it_is_calculated(engine, monkeypatch, method, bars):  # type: ignore[no-untyped-def]
    """Every start of the fit through what another worker would do with it: load the offer, calculate, hand back."""
    X, y = _data()
    y_bars = np.linspace(0.1, 0.5, len(y)) if bars == "each" else bars
    fit = {"n_restarts": 3, "method": method, "y_bars": y_bars}
    np.random.seed(7)
    here = Refiner(engine, 2).fit(EXPRESSION, X, y, **fit)
    asked = []

    @start_board.contextmanager
    def elsewhere(job: Callable[[], Any], starts: Any, **options: Any) -> Iterator[Callable[[int], Any]]:
        function = Refiner.load_start(SimpliPyEngine.load("base"), pickle.loads(pickle.dumps(job())))

        def outcome(number: int) -> Any:
            asked.append(number)
            data = pickle.dumps(function(pickle.loads(pickle.dumps(starts[number]))))
            assert len(data) <= options["room"], "the outcome must fit into the room it is given"
            return pickle.loads(data)

        yield outcome

    monkeypatch.setattr(refine, "share_starts", elsewhere)
    np.random.seed(7)
    there = Refiner(engine, 2).fit(EXPRESSION, X, y, **fit)
    assert asked == [0, 1, 2]
    assert here.valid_fit and _exact(there._all_constants_values) == _exact(here._all_constants_values)


@pytest.mark.parametrize("ends_at", [0, 2])
def test_an_exception_leaves_the_random_stream_at_its_start(engine, monkeypatch, ends_at):  # type: ignore[no-untyped-def]
    """The starts after it were drawn, too, but whoever goes on after the exception draws as if they were not."""
    X, y = _data()
    calculated = []

    def fit_start(*args: Any) -> Any:
        calculated.append(args)
        if len(calculated) > ends_at:
            raise FloatingPointError("overflow")
        return np.zeros(3), np.zeros((3, 3)), 1.0

    monkeypatch.setattr(Refiner, "_fit_start", staticmethod(fit_start))
    np.random.seed(11)
    with pytest.raises(FloatingPointError):
        Refiner(engine, 2).fit(EXPRESSION, X, y, n_restarts=5)
    after = np.random.uniform()
    np.random.seed(11)
    np.random.normal(size=(ends_at + 1) * 3)
    assert np.random.uniform() == after


def test_the_starts_are_drawn_in_one_order_and_the_first_wins_a_tie(engine, monkeypatch):  # type: ignore[no-untyped-def]
    starts = []
    monkeypatch.setattr(Refiner, "_fit_start", staticmethod(lambda function, data, p0: (starts.append(p0), (p0, np.zeros((3, 3)), 1.0))[1]))
    np.random.seed(5)
    refiner = Refiner(engine, 2).fit(EXPRESSION, *_data(), p0=np.array([1.0, 2.0, 3.0]), n_restarts=4, p0_noise_kwargs={"scale": 2.0})
    np.random.seed(5)
    expected = np.random.normal(size=(4, 3), scale=2.0) + np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(np.array(starts), expected)
    np.testing.assert_array_equal(np.array([constants for constants, _, _ in refiner.all_constants_values]), expected)
