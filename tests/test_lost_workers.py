"""The data stream replaces a worker process that dies, fills its slot with another batch (the same one in a seeded
stream), and stops when it loses too many.

The workers kill themselves at exact moments (``worker_deaths.py``), so nothing here depends on timing. A stream that
waits for a dead worker would wait for ever: the tests run under a deadline, which only such a stream reaches.
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import logging
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any, Callable, Iterator, TypeVar

import numpy as np
import pytest
import torch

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
    """The directory for ``worker_deaths.set_plan``, which is undone after the test."""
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


def stream(dataset: FlashANSRDataset, steps: int, workers: int, batch_size: int = BATCH, **options: Any) -> list[str]:
    """The digests of ``steps`` batches."""
    return within_the_deadline(lambda: [digest(batch) for batch in dataset.iterate(
        steps=steps, batch_size=batch_size, num_workers=workers, max_seq_len=MAX_SEQ_LEN, **options)])


def warnings_of(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == streaming.__name__]


def in_a_new_process(directory: Any, out: str, batch_size: int = BATCH, **options: Any) -> list[dict[str, Any]]:
    """The batches that ``dataset.iterate(**options)`` yields in a Python process of its own. The process seeds the
    generators it has for everybody's use (``random``, numpy's, torch's) with 0, as a training script may."""
    script = directory / "new_process.py"
    script.write_text(
        "import json, random, sys\n"
        f"sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})\n"
        "import numpy, torch\n"
        "from test_lost_workers import CONFIG, MAX_SEQ_LEN, FlashANSRDataset\n"
        "if __name__ == '__main__':\n"
        "    for seed in (random.seed, numpy.random.seed, torch.manual_seed):\n"
        "        seed(0)\n"
        "    dataset = FlashANSRDataset.from_config(CONFIG)\n"
        "    torch.save(list(dataset.iterate(num_workers=1, max_seq_len=MAX_SEQ_LEN, persistent=True,\n"
        "                                    **json.loads(sys.argv[2]))), sys.argv[1])\n")
    path = str(directory / out)
    ended = subprocess.run([sys.executable, str(script), path, json.dumps({"batch_size": batch_size, **options})],
                           capture_output=True, text=True, timeout=DEADLINE_S)
    assert ended.returncode == 0, ended.stderr
    return torch.load(path, weights_only=False)


def exactly(value: Any) -> Any:
    """``value`` with every array in it as its type, shape and bytes."""
    if isinstance(value, torch.Tensor):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return str(value.dtype), value.shape, value.tobytes()
    if isinstance(value, dict):
        return {key: exactly(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [exactly(item) for item in value]
    return repr(value)


@pytest.fixture
def lost(dataset: FlashANSRDataset, directory: str) -> Iterator[list[dict[str, Any]]]:
    """The batches lost at the moment ``send``, as ``dataset`` would have yielded them. Each is complete in its slot and
    in the payload the worker was about to send, and it is read when the death is logged: after that, the slot is filled
    again."""
    batches: list[dict[str, Any]] = []

    class Reader(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            slot = re.search(r" was filling slot (\d+)", record.getMessage())
            assert slot is not None
            batches.append(dataset._assemble_batch(
                int(slot[1]), worker_deaths.payload(directory, len(batches)), None, persistent=True))

    reader = Reader()
    logging.getLogger(streaming.__name__).addHandler(reader)
    try:
        yield batches
    finally:
        logging.getLogger(streaming.__name__).removeHandler(reader)


def test_a_worker_killed_in_the_middle_of_a_batch_is_replaced(
        dataset: FlashANSRDataset, directory: str, caplog: pytest.LogCaptureFixture) -> None:
    worker_deaths.set_plan(directory, "draw", nth=6)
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
    worker_deaths.set_plan(directory, moment, nth=nth)
    assert len(stream(dataset, steps=8, workers=2)) == 8
    assert len(worker_deaths.died(directory)) == 1
    assert dataset.stream_counters["n_worker_deaths"] == 1
    for process in worker_deaths.started(directory).values():
        assert process["arguments"] == ["Connection", "Connection"]


def test_the_last_batch_is_drawn_again_by_a_spawned_worker(dataset: FlashANSRDataset, directory: str) -> None:
    """The only worker dies with the last batch. Its replacement is started from a thread, while the main process may
    use CUDA: it is spawned, never forked, and finds nothing of the main process."""
    worker_deaths.set_plan(directory, "send", nth=3)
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
    worker_deaths.set_plan(directory, "send", nth=4, times=2)
    assert stream(dataset, steps=8, workers=1, seed=0) == undisturbed
    assert len(set(undisturbed)) == 8
    assert len(worker_deaths.died(directory)) == 2
    assert (counters["n_worker_deaths"], dataset.stream_counters["n_worker_deaths"]) == (0, 2)


def seed_of(message: str) -> int:
    """The seed of the lost batch that the log line of a death in an unseeded stream names."""
    found = re.search(r" and was filling slot \d+ with the batch of seed (\d+)\. ", message)
    assert found is not None, message
    return int(found[1])


@pytest.mark.parametrize("seed", [None, 0])
def test_the_log_names_the_draw_and_the_draw_can_be_made_again(
        dataset: FlashANSRDataset, directory: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
        seed: int | None) -> None:
    """Two processes in turn are killed with their tenth problem, in the second row of their third batch. An unseeded
    stream's line names that batch's own seed, a seeded stream's the batch's number too, and the problem is there again,
    value by value."""
    worker_deaths.set_plan(directory, "draw", nth=10, times=2)
    assert len(stream(dataset, steps=5, workers=1, seed=seed)) == 5
    messages = warnings_of(caplog)
    assert len(messages) == 2
    monkeypatch.setattr(streaming, "_producer_worker", worker_deaths.REAL_WORKER)
    for turn, message in enumerate(messages):
        if seed is None:
            assert ". It was drawing row 2. Deaths" in message
            steps, named = 1, seed_of(message)
        else:
            assert ". It was drawing row 2 of batch 3 of the one-worker stream with seed 0. Deaths" in message
            steps, named = 3, seed
        *_, again = within_the_deadline(lambda: list(dataset.iterate(
            steps=steps, batch_size=BATCH, num_workers=1, max_seq_len=MAX_SEQ_LEN, seed=named, persistent=True)))
        problem = worker_deaths.drawn(directory, turn)
        assert again["expression"][1] == problem["expression"]
        assert again["y_tensors"][1, :len(problem["y"]), 0].tolist() == problem["y"]


@pytest.mark.parametrize("n_per_equation", [1, 3])
def test_a_new_process_makes_the_lost_batch_again(
        dataset: FlashANSRDataset, directory: str, lost: list[dict[str, Any]], tmp_path: Any,
        caplog: pytest.LogCaptureFixture, n_per_equation: int) -> None:
    """With nothing but the seed in the log line and the stream's settings, byte for byte. The worker had delivered four
    batches: its catalog has literals left that it drew for later expressions, and with three problems per expression
    two of the last expression's are left. About half the expressions hold such a literal, so 16 of them do somewhere."""
    settings: dict[str, Any] = {"batch_size": 16, "n_per_equation": n_per_equation}
    worker_deaths.set_plan(directory, "send", nth=5)
    assert len(stream(dataset, steps=5, workers=1, **settings)) == 5
    (message,) = warnings_of(caplog)
    assert "It had delivered 4 batches and was filling slot " in message
    (again,) = in_a_new_process(tmp_path, "again.pt", steps=1, seed=seed_of(message), **settings)
    (batch,) = lost
    assert again.keys() == batch.keys()
    for key, value in batch.items():
        assert exactly(again[key]) == exactly(value), key


def test_an_unseeded_stream_goes_on_with_another_batch(
        dataset: FlashANSRDataset, directory: str, lost: list[dict[str, Any]], caplog: pytest.LogCaptureFixture) -> None:
    """A draw that crashes its worker each time can't hold the stream up. (A seeded stream draws the lost batch again:
    test_a_seeded_stream_with_deaths_is_the_stream_its_seed_names.)"""
    worker_deaths.set_plan(directory, "send", nth=2, times=2)
    delivered = stream(dataset, steps=6, workers=1)
    assert len(delivered) == 6
    assert len({seed_of(message) for message in warnings_of(caplog)}) == 2
    assert len({*delivered, *(digest(batch) for batch in lost)}) == 6 + 2


def test_a_second_start_draws_other_batches(tmp_path: Any) -> None:
    """A run that resumes starts its stream anew, in a process whose own generators may be in the same state as the
    first one's were. No batch of the first start comes again."""
    first, second = ([digest(batch) for batch in in_a_new_process(tmp_path, name, steps=4)] for name in ("1.pt", "2.pt"))
    assert len({*first, *second}) == 8


def test_a_source_that_ends_goes_on_from_batch_to_batch() -> None:
    """A source with a ``size`` enumerates that many expressions, in order. Its batches go on in it, also without a seed:
    a new source for each batch would begin with the same expressions."""
    source = {**CONFIG["source"], "sampling": {**CONFIG["source"]["sampling"], "size": 5 * BATCH}}
    dataset = FlashANSRDataset.from_config({**CONFIG, "source": source})
    batches = within_the_deadline(lambda: [tuple(batch["skeleton_hash"]) for batch in dataset.iterate(
        steps=3, batch_size=BATCH, num_workers=1, max_seq_len=MAX_SEQ_LEN)])
    assert len(set(batches)) == 3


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
    worker_deaths.set_plan(directory, "serve", nth=6)    # worker w serves the entries w, w + 2, ...: in its second batch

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
    assert re.search(r" with the file entries \[(8, 10, 12\]\. It was on row 2, the file entry 10|"
                     r"9, 11, 13\]\. It was on row 2, the file entry 11)\. Deaths", message)


def test_a_stream_that_keeps_losing_workers_stops(
        dataset: FlashANSRDataset, directory: str, caplog: pytest.LogCaptureFixture) -> None:
    dataset._stream.max_worker_deaths = 2
    worker_deaths.set_plan(directory, "draw", nth=2, times=100)
    with pytest.raises(RuntimeError) as raised:
        stream(dataset, steps=4, workers=1)
    dead = worker_deaths.died(directory)
    assert len(dead) == 3
    first, *lines = str(raised.value).splitlines()
    assert first == ("The data stream stops: 3 of its worker processes died within 1000 batches, and "
                     "max_worker_deaths is 2.")
    messages = warnings_of(caplog)
    assert lines == [f"- worker 0 (pid {pid}) died: {KILLED}. It had delivered 0 batches and was filling slot 0 "
                     f"with the batch of seed {seed_of(message)}. It was drawing row 2" for pid, message in zip(dead, messages)]
    assert [message.split(" so far: ")[1] for message in messages] == [
        "1. A new worker takes over.", "2. A new worker takes over.", "3. The stream stops."]


@pytest.mark.parametrize("moment, error", [
    ("draw_raises", "ValueError: a made-up failure"), ("set_up_raises", "ValueError: a made-up failure"),
    ("draw_panics", "Panic: a made-up failure"), ("draw_exits", "SystemExit: 3")])
def test_an_exception_in_a_worker_stops_the_stream(
        dataset: FlashANSRDataset, directory: str, caplog: pytest.LogCaptureFixture, moment: str, error: str) -> None:
    """Any exception: a panic in Rust code is a BaseException and no Exception."""
    worker_deaths.set_plan(directory, moment, nth=6, times=100)
    with pytest.raises(RuntimeError, match=f"A data worker failed: {error}") as raised:
        stream(dataset, steps=8, workers=2)
    assert "Traceback" in str(raised.value)
    assert warnings_of(caplog) == []


def test_a_worker_that_exits_by_itself_stops_the_stream(
        dataset: FlashANSRDataset, directory: str, caplog: pytest.LogCaptureFixture) -> None:
    """It fails outside the worker function and can send nothing. No signal ended it, so it is not replaced."""
    worker_deaths.set_plan(directory, "start_raises")
    with pytest.raises(RuntimeError) as raised:
        stream(dataset, steps=2, workers=1)
    (pid,) = worker_deaths.started(directory)
    assert str(raised.value).splitlines() == [
        "A data worker ended by itself, not by a signal; its error output says more.",
        f"- worker 0 (pid {pid}) died: exit code 1. It had delivered 0 batches and had no job. It was not drawing"]
    assert warnings_of(caplog) == []


def test_workers_that_are_told_to_end_leave_nothing_behind(dataset: FlashANSRDataset) -> None:
    """They end in the middle of a batch, and still release the named semaphores of the libraries they import."""
    def run() -> list[int | None]:
        batches = dataset.iterate(steps=100_000, batch_size=BATCH, num_workers=2, max_seq_len=MAX_SEQ_LEN)
        delivered = set()
        while len(delivered) < 2:   # until both are up: one that is told to end while it makes a semaphore leaves it
            next(batches)
            delivered.add(dataset.last_batch_worker)
        pids = [process.pid for process in multiprocessing.active_children()]
        batches.close()
        return pids

    pids = within_the_deadline(run)
    assert len(pids) == 2
    assert not [name for name in os.listdir("/dev/shm") if any(f"-{pid}-" in name for pid in pids)]


def test_a_worker_ends_when_the_exception_of_its_signal_is_dropped(
        dataset: FlashANSRDataset, directory: str, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture) -> None:
    """Told to end, a worker ends before its next draw, and before it waits for its next job, even where the code it
    was in drops the exception that the signal raised."""
    worker_deaths.set_plan(directory, "draw_drops_signal", nth=2)
    assert len(stream(dataset, steps=6, workers=2)) == 6
    (told,) = worker_deaths.died(directory)
    (message,) = warnings_of(caplog)
    assert f"(pid {told}) died: SIGTERM. It had delivered 0 batches and was filling slot " in message

    monkeypatch.setattr(streaming, "_told_to_end", True)
    with pytest.raises(streaming._Terminated):
        next(streaming._worker_jobs(None, 0))  # type: ignore[arg-type]


def test_a_shutdown_while_a_replacement_starts(dataset: FlashANSRDataset, directory: str) -> None:
    worker_deaths.set_plan(directory, "send", nth=2, then_hang=True)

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


def test_a_main_script_that_fails_with_a_stream_open_ends_cleanly(tmp_path: Any) -> None:
    """The stream is shut down at exit, and again when the interpreter drops its generator: the script's own traceback
    is all that is printed."""
    script = tmp_path / "main.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})\n"
        "from test_lost_workers import BATCH, CONFIG, MAX_SEQ_LEN, FlashANSRDataset\n"
        "if __name__ == '__main__':\n"
        "    dataset = FlashANSRDataset.from_config(CONFIG)\n"
        "    batches = dataset.iterate(steps=8, batch_size=BATCH, num_workers=1, max_seq_len=MAX_SEQ_LEN)\n"
        "    next(batches)\n"
        "    print(*(shm.name for shm in dataset._stream._shms.values()))\n"
        "    raise ValueError('the script fails')\n")
    ended = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=DEADLINE_S)
    assert ended.returncode == 1
    assert ended.stderr.count("Traceback") == 1 and "Exception ignored" not in ended.stderr, ended.stderr
    assert ended.stderr.rstrip().endswith("ValueError: the script fails")
    names = ended.stdout.split()
    assert names and not [name for name in names if os.path.exists(f"/dev/shm/{name}")]


def test_a_garbage_collection_in_the_supervisor_shuts_the_stream_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataset that was dropped with its stream open is freed wherever the garbage collector runs next, here in the
    supervisor thread, which can't wait for itself."""
    before = set(multiprocessing.active_children())
    ignored: list[Any] = []
    monkeypatch.setattr(sys, "unraisablehook", ignored.append)
    dataset = FlashANSRDataset.from_config(CONFIG)
    batches = dataset.iterate(steps=50, batch_size=BATCH, num_workers=1, max_seq_len=MAX_SEQ_LEN)
    within_the_deadline(batches.__next__)
    supervisor = dataset._stream._supervisor
    assert supervisor is not None
    names = [shm.name for shm in dataset._stream._shms.values()]
    shut_down_by: list[threading.Thread] = []
    shutdown = streaming.SharedMemoryWorkerPool.shutdown

    def recording(pool: Any) -> None:
        shut_down_by.append(threading.current_thread())
        shutdown(pool)

    def loads(message: bytes) -> Any:
        payload = streaming_loads(message)
        gc.collect()
        return payload

    streaming_loads = streaming.pickle.loads
    monkeypatch.setattr(streaming.SharedMemoryWorkerPool, "shutdown", recording)
    monkeypatch.setattr(streaming, "pickle", SimpleNamespace(loads=loads, dumps=streaming.pickle.dumps))
    pool = dataset._stream
    cycle: list[Any] = [dataset, batches]
    cycle.append(cycle)
    gc.disable()
    try:
        del dataset, batches, cycle
        pool.submit_job(0, None)  # one more batch for the supervisor to receive
        del pool
        supervisor.join(DEADLINE_S)
    finally:
        gc.enable()
    assert not supervisor.is_alive()
    assert shut_down_by and set(shut_down_by) == {supervisor}
    assert ignored == []
    assert set(multiprocessing.active_children()) <= before
    assert not [name for name in names if os.path.exists(f"/dev/shm/{name}")]


@pytest.mark.parametrize("exitcode, killed_here, assigned, place, description", [
    (-signal.SIGKILL, False, [(3, 2 ** 127), (4, 6)], (8, 17),
     f"died: {KILLED}. It had delivered 7 batches and was filling slot 3 with the batch of seed "
     "170141183460469231731687303715884105728. It was drawing row 17"),
    (-signal.SIGSEGV, False, [(3, 0)], (8, 0),
     "died: SIGSEGV. It had delivered 7 batches and was filling slot 3 with the batch of seed 0. It was not drawing"),
    (-signal.SIGKILL, False, [(3, None), (4, None)], (8, 17),
     f"died: {KILLED}. It had delivered 7 batches and was filling slot 3. It was drawing row 17 of batch 8 of worker 1 "
     "in the stream with seed 5"),
    (-signal.SIGSEGV, False, [(3, None)], (8, 0),
     "died: SIGSEGV. It had delivered 7 batches and was filling slot 3. It was not drawing"),
    (128 + signal.SIGTERM, False, [], (7, 0),
     "died: SIGTERM. It had delivered 7 batches and had no job. It was not drawing"),
    (3, False, [(3, (8, 10))], (8, 2),
     "died: exit code 3. It had delivered 7 batches and was filling slot 3 with the file entries [8, 10]. It was on "
     "row 2, the file entry 10"),
    (-signal.SIGKILL, True, [], (7, 0),
     "died: its result pipe closed, and it was killed when it had not ended 5 s later. It had delivered 7 batches and "
     "had no job. It was not drawing"),
])
def test_what_is_said_of_a_death(exitcode: int, killed_here: bool, assigned: Any, place: tuple[int, int],
                                 description: str) -> None:
    """A SIGKILL the stream sent itself is not taken for one from outside."""
    worker: Any = SimpleNamespace(index=1, process=SimpleNamespace(pid=99, exitcode=exitcode), assigned=assigned,
                                  delivered=7)
    seeded = bool(assigned) and assigned[0][1] is None
    said = streaming._describe_death(worker, killed_here, (5, 1) if seeded else None, *place)
    assert said == f"worker 1 (pid 99) {description}"


def test_a_stream_shut_down_by_its_consumer_says_so(dataset: FlashANSRDataset) -> None:
    batches = dataset.iterate(steps=8, batch_size=BATCH, num_workers=1, max_seq_len=MAX_SEQ_LEN)
    within_the_deadline(batches.__next__)
    dataset.shutdown()
    with pytest.raises(RuntimeError, match="not properly initialized"):
        within_the_deadline(batches.__next__)


def test_the_limit_is_a_dataset_option() -> None:
    assert FlashANSRDataset.from_config(CONFIG)._stream.max_worker_deaths == 10
    assert FlashANSRDataset.from_config({**CONFIG, "max_worker_deaths": 0})._stream.max_worker_deaths == 0
    for value in (-1, 2.5, "3", True):
        with pytest.raises(ValueError, match="max_worker_deaths must be a non-negative integer"):
            FlashANSRDataset.from_config({**CONFIG, "max_worker_deaths": value})
