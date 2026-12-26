"""Data workers that die at an exact moment, for ``test_lost_workers.py`` and the data-parallel tests (``test_ddp.py``).

:func:`set_plan` puts :func:`worker` in the place of the stream's worker function. Each worker process then runs the real
function, and the first ``times`` processes that come to the chosen moment kill themselves there with SIGKILL, as the
system does when memory runs out. No clock decides anything: the moment is a call inside the worker, and a file that
only one process can create says whose turn it is.
"""
from __future__ import annotations

import json
import os
import pickle
import signal
import struct
import time
from multiprocessing import connection
from typing import Any

import flash_ansr.data.streaming as streaming

REAL_WORKER = streaming._producer_worker
PLAN = "FLASH_ANSR_TEST_WORKER_DEATHS"

#: Set in the main process by :func:`set_plan`. A process that finds it set was forked; a spawned one starts without it.
MAIN_PROCESS: int | None = None

#: Where a worker can die (its ``nth`` time there), or raise.
MOMENTS = (
    "draw",             # it draws a problem, in the middle of a batch (``drawn.<k>`` holds the problem)
    "draw_drops_signal",  # it gets SIGTERM in the middle of a batch, in code that drops the exception this raises
    "serve",            # it serves an entry of a fixed set, in the middle of a batch
    "take",             # it is about to read from its job pipe
    "send",             # a batch is written, and it is about to send the payload (``payload.<k>`` holds it)
    "send_half",        # half of a payload is sent
    "draw_raises",      # an exception instead of a death, in the middle of a batch
    "draw_panics",      # the same with a BaseException that is no Exception, as a panic in Rust code arrives
    "draw_exits",       # the same with a call of sys.exit
    "set_up_raises",    # an exception before the first batch
    "start_raises",     # an exception before the worker function runs, as when an import fails
)


class Panic(BaseException):
    pass


#: What a worker raises instead of dying, by the moment.
RAISES = {"draw_raises": ValueError("a made-up failure"), "draw_panics": Panic("a made-up failure"),
          "draw_exits": SystemExit(3)}


def set_plan(directory: str, moment: str, nth: int = 1, times: int = 1, then_hang: bool = False) -> None:
    """Let the workers of every stream this process starts from now on follow the plan. ``directory`` (empty) gets a
    file ``started.<pid>`` per worker process and a file ``died.<k>`` holding the pid of each that died. With
    ``then_hang``, a process that starts after a death stops while it is still starting, and says so in ``hangs``."""
    global MAIN_PROCESS
    assert moment in MOMENTS, moment
    MAIN_PROCESS = os.getpid()
    os.environ[PLAN] = json.dumps({"directory": directory, "moment": moment, "nth": nth, "times": times,
                                   "then_hang": then_hang})
    streaming._producer_worker = worker


def started(directory: str) -> dict[int, dict[str, Any]]:
    """Per worker process that came up, by pid: the ``MAIN_PROCESS`` it found and the types of its arguments."""
    found = {}
    for name in os.listdir(directory):
        if name.startswith("started."):
            with open(os.path.join(directory, name)) as handle:
                found[int(name.split(".")[1])] = json.load(handle)
    return found


def died(directory: str) -> list[int]:
    """The pids of the workers that killed themselves, in order."""
    pids = []
    while os.path.exists(path := os.path.join(directory, f"died.{len(pids)}")):
        with open(path) as handle:
            pids.append(int(handle.read()))
    return pids


def drawn(directory: str, turn: int = 0) -> dict[str, Any]:
    """The expression and the y values of the problem that the ``turn``-th worker to die at ``draw`` had drawn."""
    with open(os.path.join(directory, f"drawn.{turn}")) as handle:
        return json.load(handle)


def payload(directory: str, turn: int = 0) -> dict[str, Any]:
    """The payload that the ``turn``-th worker to die at ``send`` was about to send."""
    with open(os.path.join(directory, f"payload.{turn}"), "rb") as handle:
        return pickle.load(handle)


def wait_for(path: str) -> None:
    """Wait until another process has written ``path`` (the caller sets the deadline)."""
    while not os.path.exists(path):
        time.sleep(0.02)


def _write(path: str, content: str | bytes) -> None:
    with open(path + ".part", "wb") as handle:
        handle.write(content.encode() if isinstance(content, str) else content)
    os.rename(path + ".part", path)


def worker(*args: Any) -> None:
    """The stream's worker function, with the moment of the plan built in."""
    plan = json.loads(os.environ[PLAN])
    directory, moment = plan["directory"], plan["moment"]
    _write(os.path.join(directory, f"started.{os.getpid()}"),
           json.dumps({"inherited": MAIN_PROCESS, "arguments": [type(arg).__name__ for arg in args]}))
    if plan["then_hang"] and died(directory):
        _write(os.path.join(directory, "hangs"), str(os.getpid()))
        while True:
            signal.pause()
    if moment == "start_raises":
        raise ImportError("a made-up failure")
    calls, turns = [0], [0]

    def now() -> bool:
        """Whether this call is the moment, and this process one of those it is meant for."""
        calls[0] += 1
        if calls[0] != plan["nth"]:
            return False
        for turn in range(plan["times"]):
            try:
                with open(os.path.join(directory, f"died.{turn}"), "x") as handle:
                    handle.write(str(os.getpid()))
                turns[0] = turn
                return True
            except FileExistsError:
                continue
        return False

    def die() -> None:
        os.kill(os.getpid(), signal.SIGKILL)

    def drop_signal() -> None:
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(60)
        except SystemExit:
            pass

    if moment in ("draw", "draw_drops_signal") or moment in RAISES:
        class Source(streaming.ProblemSource):  # type: ignore[misc]
            def __iter__(self) -> Any:
                for problem in super().__iter__():
                    if not problem.is_placeholder and now():
                        if moment in RAISES:
                            raise RAISES[moment]
                        if moment == "draw_drops_signal":
                            drop_signal()
                            yield problem
                            continue
                        _write(os.path.join(directory, f"drawn.{turns[0]}"), json.dumps(
                            {"expression": list(problem.skeleton), "y": problem.y_support.ravel().tolist()}))
                        die()
                    yield problem

        streaming.ProblemSource = Source  # type: ignore[misc]
    elif moment == "set_up_raises":
        def broken(*_: Any, **__: Any) -> None:
            raise ValueError("a made-up failure")

        streaming.ProblemSource = broken  # type: ignore[assignment, misc]
    elif moment == "serve":
        example_rng = streaming.example_rng

        def rng(*entry: Any) -> Any:
            if now():
                die()
            return example_rng(*entry)

        streaming.example_rng = rng
    elif moment == "take":
        receive = connection.Connection._recv_bytes

        def recv_bytes(self: Any, maxsize: Any = None) -> Any:
            if now():
                die()
            return receive(self, maxsize)

        connection.Connection._recv_bytes = recv_bytes
    else:
        send = connection.Connection._send_bytes

        def send_bytes(self: Any, buf: Any) -> None:
            if len(buf) > 0 and now():  # an empty message asks for a job
                if moment == "send_half":
                    message = struct.pack("!i", len(buf)) + bytes(buf)
                    os.write(self._handle, message[:len(message) // 2])
                else:
                    _write(os.path.join(directory, f"payload.{turns[0]}"), bytes(buf))
                die()
            send(self, buf)

        connection.Connection._send_bytes = send_bytes
    REAL_WORKER(*args)
