"""The data stream replaces a worker process that dies, draws its batch again, and stops when it loses too many.

The workers kill themselves at exact moments (``worker_deaths.py``), so nothing here depends on timing. A stream that
waits for a dead worker would wait for ever: the tests run under a deadline, which only such a stream reaches.
"""
from __future__ import annotations

import contextlib
import hashlib
import logging
import multiprocessing
import os
import signal
from types import SimpleNamespace
from typing import Any, Callable, Iterator, TypeVar

import pytest

import worker_deaths
from flash_ansr import FlashANSRDataset, get_path
from flash_ansr.data import streaming

DEADLINE_S = 300
BATCH = 4
MAX_SEQ_LEN = 64
KILLED = "SIGKILL, killed from outside, possibly out of memory"

CONFIG: dict[str, Any] = {
    "source": {
        "catalog": {
            "type": "lample_charton",
            "simplipy_engine": "base",
            "holdout_pools": [],
            "sample_strategy": {
                "n_operator_distribution": "length_proportional", "min_operators": 1, "max_operators": 4, "power": 1,
                "max_length": 15, "max_tries": 1, "independent_dimensions": True},
            "allow_nan": False,
            "simplify": True,
            "literal_prior": {"name": "normal", "kwargs": {"loc": 0, "scale": 5}},
            "support_sampler": {
                "support_prior": {"name": "uniform",
                                  "kwargs": {"low": -5, "high": 5, "min_value": -5, "max_value": 5}},
                "n_support_prior": {"name": "uniform",
                                    "kwargs": {"low": 12, "high": 16, "min_value": 12, "max_value": 16}}},
            "variables": ["x1", "x2", "x3"],
            "operator_weights": {"+": 10, "-": 10, "*": 10, "sin": 2}},
        "sampling": {"n_support": "prior", "n_validation": 0, "noise": 0.0}},
    "tokenizer": get_path("configs", "test", "tokenizer.yaml"),
    "target_dialect": "tagged",
}

T = TypeVar("T")


def within_the_deadline(function: Callable[[], T]) -> T:
    """``function()``, or a TimeoutError in it once ``DEADLINE_S`` have passed."""
    def expire(*_: Any) -> None:
        raise TimeoutError(f"not done after {DEADLINE_S} s")

    before = signal.signal(signal.SIGALRM, expire)
    signal.alarm(DEADLINE_S)
    try:
        return function()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


@pytest.fixture
def directory(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> str:
    """The directory for ``worker_deaths.arm``, which is undone after the test."""
    monkeypatch.setenv(worker_deaths.PLAN, "")
    monkeypatch.setattr(streaming, "_producer_worker", streaming._producer_worker)
    caplog.set_level(logging.WARNING)
    return str(tmp_path)


@pytest.fixture
def dataset() -> Iterator[FlashANSRDataset]:
    """A stream of the small catalog. After the test, none of its processes and none of its shared memory is left."""
    before = set(multiprocessing.active_children())
    dataset = FlashANSRDataset.from_config(CONFIG)
    shared_memory: set[str] = set()
    initialize = dataset._stream.initialize

    def recording(**settings: Any) -> None:
        initialize(**settings)
        shared_memory.update(shm.name for shm in dataset._stream._shms.values())

    dataset._stream.initialize = recording  # type: ignore[method-assign]
    try:
        yield dataset
    finally:
        within_the_deadline(dataset.shutdown)
    assert set(multiprocessing.active_children()) <= before
    assert shared_memory
    assert not [name for name in shared_memory if os.path.exists(f"/dev/shm/{name}")]


def digest(batch: dict[str, Any], row: int | None = None) -> str:
    """A digest of a batch's arrays and skeletons, or of one row's."""
    rows = slice(None) if row is None else slice(row, row + 1)
    parts = hashlib.sha256(repr([list(skeleton) for skeleton in batch["skeleton_hash"][rows]]).encode())
    for key in ("input_ids", "x_tensors", "y_tensors", "data_attn_mask"):
        parts.update(batch[key][rows].numpy().tobytes())
    return parts.hexdigest()


def stream(dataset: FlashANSRDataset, steps: int, workers: int, **options: Any) -> list[str]:
    """The digests of ``steps`` batches."""
    return within_the_deadline(lambda: [digest(batch) for batch in dataset.iterate(
        steps=steps, batch_size=BATCH, num_workers=workers, max_seq_len=MAX_SEQ_LEN, **options)])


def warnings_of(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == streaming.__name__]


def test_a_worker_killed_in_the_middle_of_a_batch_is_replaced(
        dataset: FlashANSRDataset, directory: str, caplog: pytest.LogCaptureFixture) -> None:
    worker_deaths.arm(directory, "draw", nth=6)
    live: list[int | None] = []

    def run() -> int:
        n_batches = 0
        for _ in dataset.iterate(steps=12, batch_size=BATCH, num_workers=2, max_seq_len=MAX_SEQ_LEN):
            n_batches += 1
            if n_batches == 12:     # the lost batch has been drawn again, so the replacement runs
                live.extend(process.pid for process in multiprocessing.active_children())
        return n_batches

    assert within_the_deadline(run) == 12
    (dead,) = worker_deaths.died(directory)
    assert len(live) == 2 and dead not in live
    (message,) = warnings_of(caplog)
    assert f"(pid {dead}) died: {KILLED}. It had delivered " in message
    assert " and was filling slot " in message
    assert "Deaths in this stream so far: 1. A new worker takes over." in message
    assert dataset.stream_counters["n_worker_deaths"] == 1


@pytest.mark.parametrize("moment, nth", [("take", 1), ("take", 2), ("send", 2), ("send_half", 2)])
def test_a_death_while_it_reads_or_sends_leaves_the_others_running(
        dataset: FlashANSRDataset, directory: str, moment: str, nth: int) -> None:
    """The moments at which a worker with a shared queue holds the queue's lock. The workers share none: each gets a
    pipe for its jobs and one for its results, and nothing else."""
    worker_deaths.arm(directory, moment, nth=nth)
    assert len(stream(dataset, steps=8, workers=2)) == 8
    assert len(worker_deaths.died(directory)) == 1
    assert dataset.stream_counters["n_worker_deaths"] == 1
    for process in worker_deaths.started(directory).values():
        assert process["arguments"] == ["Connection", "Connection"]


def test_the_last_batch_is_drawn_again_by_a_spawned_worker(dataset: FlashANSRDataset, directory: str) -> None:
    """The only worker dies with the last batch. Its replacement is started from a thread, while the main process may
    use CUDA: it is spawned, never forked, and finds nothing of the main process."""
    worker_deaths.arm(directory, "send", nth=3)
    assert len(stream(dataset, steps=3, workers=1)) == 3
    assert streaming._MP.get_start_method() == "spawn"
    started = worker_deaths.started(directory)
    assert len(started) == 2 and set(worker_deaths.died(directory)) < set(started)
    assert [process["inherited"] for process in started.values()] == [None, None]


def test_a_seeded_stream_with_deaths_is_the_stream_its_seed_names(
        dataset: FlashANSRDataset, directory: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two processes in turn deliver three batches and die with the fourth. The deaths lie further apart than the
    window, so they don't add up to more than the limit."""
    undisturbed = stream(dataset, steps=8, workers=1, seed=0)
    counters = dict(dataset.stream_counters)
    monkeypatch.setattr(streaming, "WORKER_DEATH_WINDOW", 3)
    dataset._stream.max_worker_deaths = 1
    worker_deaths.arm(directory, "send", nth=4, times=2)
    assert stream(dataset, steps=8, workers=1, seed=0) == undisturbed
    assert len(set(undisturbed)) == 8
    assert len(worker_deaths.died(directory)) == 2
    assert (counters["n_worker_deaths"], dataset.stream_counters["n_worker_deaths"]) == (0, 2)


def test_a_replacement_serves_the_dead_workers_entries_of_a_fixed_set(
        directory: str, tmp_path: Any, caplog: pytest.LogCaptureFixture) -> None:
    from flash_ansr.data.fixed_set_build import build_fixed_set

    size = 14
    path = str(tmp_path / "fixed.npz")
    log = build_fixed_set(CONFIG, path, size=size, seed=0, max_seq_len=MAX_SEQ_LEN, batch_size=BATCH, num_workers=1)
    # The limit is no part of the recipe: the file serves a config that sets it.
    dataset = FlashANSRDataset.from_config({**CONFIG, "max_worker_deaths": 3,
                                            "fixed_set": {"path": path, "sha256": log["sha256"]}})
    assert dataset._stream.max_worker_deaths == 3
    worker_deaths.arm(directory, "serve", nth=6)    # worker w serves the entries w, w + 2, ...: in its second batch

    def one_pass() -> list[tuple[int, str]]:
        return [(index, digest(batch, row)) for batch in dataset.iterate(
            batch_size=BATCH, num_workers=2, max_seq_len=MAX_SEQ_LEN, keep_alive=True)
            for row, index in enumerate(batch["index"].tolist())]

    try:
        disturbed, undisturbed = (sorted(within_the_deadline(one_pass)) for _ in range(2))
    finally:
        within_the_deadline(dataset.shutdown)
    assert [index for index, _ in disturbed] == list(range(size))
    assert disturbed == undisturbed
    assert len(worker_deaths.died(directory)) == 1
    (message,) = warnings_of(caplog)
    assert "It had delivered 1 batch and was filling slot " in message
    assert "with the file entries [8, 10, 12]" in message or "with the file entries [9, 11, 13]" in message


def test_a_stream_that_keeps_losing_workers_stops(
        dataset: FlashANSRDataset, directory: str, caplog: pytest.LogCaptureFixture) -> None:
    dataset._stream.max_worker_deaths = 2
    worker_deaths.arm(directory, "draw", nth=2, times=100)
    with pytest.raises(RuntimeError) as raised:
        stream(dataset, steps=4, workers=1)
    dead = worker_deaths.died(directory)
    assert len(dead) == 3
    first, *lines = str(raised.value).splitlines()
    assert first == ("The data stream stops: 3 of its worker processes died within 1000 batches, and "
                     "max_worker_deaths is 2.")
    assert lines == [f"- worker 0 (pid {pid}) died: {KILLED}. It had delivered 0 batches and was filling slot 0"
                     for pid in dead]
    messages = warnings_of(caplog)
    assert [message.split(" so far: ")[1] for message in messages] == [
        "1. A new worker takes over.", "2. A new worker takes over.", "3. The stream stops."]


@pytest.mark.parametrize("moment", ["draw_raises", "set_up_raises"])
def test_an_exception_in_a_worker_stops_the_stream(
        dataset: FlashANSRDataset, directory: str, caplog: pytest.LogCaptureFixture, moment: str) -> None:
    worker_deaths.arm(directory, moment, nth=6, times=100)
    with pytest.raises(RuntimeError, match="A data worker failed: ValueError: a made-up failure") as raised:
        stream(dataset, steps=8, workers=2)
    assert "Traceback" in str(raised.value)
    assert warnings_of(caplog) == []


def test_workers_that_are_told_to_end_leave_nothing_behind(dataset: FlashANSRDataset) -> None:
    """They end in the middle of a batch, and still release the named semaphores of the libraries they import."""
    def run() -> list[int | None]:
        batches = dataset.iterate(steps=8, batch_size=BATCH, num_workers=2, max_seq_len=MAX_SEQ_LEN)
        next(batches)
        pids = [process.pid for process in multiprocessing.active_children()]
        batches.close()
        return pids

    pids = within_the_deadline(run)
    assert len(pids) == 2
    assert not [name for name in os.listdir("/dev/shm") if any(f"-{pid}-" in name for pid in pids)]


def test_a_shutdown_while_a_replacement_starts(dataset: FlashANSRDataset, directory: str) -> None:
    worker_deaths.arm(directory, "send", nth=2, then_hang=True)

    def run() -> None:
        batches = dataset.iterate(steps=8, batch_size=BATCH, num_workers=1, max_seq_len=MAX_SEQ_LEN)
        next(batches)
        worker_deaths.wait_for(os.path.join(directory, "hangs"))
        batches.close()

    within_the_deadline(run)
    assert len(worker_deaths.started(directory)) == 2


@pytest.mark.parametrize("dies", ["before the workers are told to end", "after the workers are told to end"])
def test_a_death_during_a_shutdown(dataset: FlashANSRDataset, monkeypatch: pytest.MonkeyPatch, dies: str) -> None:
    def kill_the_workers() -> None:
        for process in multiprocessing.active_children():
            assert process.pid is not None
            with contextlib.suppress(ProcessLookupError):   # it has already ended
                os.kill(process.pid, signal.SIGKILL)

    def run() -> None:
        batches = dataset.iterate(steps=8, batch_size=BATCH, num_workers=2, max_seq_len=MAX_SEQ_LEN)
        next(batches)
        wake = dataset._stream._wake_writer
        assert wake is not None
        send = wake.send_bytes

        def send_and_kill(message: bytes) -> None:
            assert message == streaming._STOP
            if dies.startswith("before"):
                kill_the_workers()
            send(message)
            if dies.startswith("after"):
                kill_the_workers()

        monkeypatch.setattr(wake, "send_bytes", send_and_kill)
        batches.close()

    within_the_deadline(run)


@pytest.mark.parametrize("exitcode, killed_here, assigned, description", [
    (-signal.SIGKILL, False, [(3, None), (4, None)], f"died: {KILLED}. It had delivered 7 batches and was filling slot 3"),
    (-signal.SIGSEGV, False, [], "died: SIGSEGV. It had delivered 7 batches and had no job"),
    (128 + signal.SIGTERM, False, [], "died: SIGTERM. It had delivered 7 batches and had no job"),
    (3, False, [(3, (8, 10))],
     "died: exit code 3. It had delivered 7 batches and was filling slot 3 with the file entries [8, 10]"),
    (-signal.SIGKILL, True, [],
     "died: its result pipe closed, and it was killed when it had not ended 5 s later. It had delivered 7 batches and "
     "had no job"),
])
def test_what_is_said_of_a_death(exitcode: int, killed_here: bool, assigned: Any, description: str) -> None:
    """A SIGKILL the stream sent itself is not taken for one from outside."""
    worker: Any = SimpleNamespace(index=1, process=SimpleNamespace(pid=99, exitcode=exitcode), assigned=assigned,
                                  delivered=7)
    assert streaming._describe_death(worker, killed_here) == f"worker 1 (pid 99) {description}"


def test_the_limit_is_a_dataset_option() -> None:
    assert FlashANSRDataset.from_config(CONFIG)._stream.max_worker_deaths == 10
    assert FlashANSRDataset.from_config({**CONFIG, "max_worker_deaths": 0})._stream.max_worker_deaths == 0
    for value in (-1, 2.5, "3", True):
        with pytest.raises(ValueError, match="max_worker_deaths must be a non-negative integer"):
            FlashANSRDataset.from_config({**CONFIG, "max_worker_deaths": value})
