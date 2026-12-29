"""Workers without a candidate of their own take single starts of the constant fits that are still running.

A candidate's constants are fitted from several starting values, one after the other
(:meth:`flash_ansr.refine.Refiner.fit`). When a problem's candidates run out, a few long fits keep a few workers busy and
the others idle. The workers of a pool therefore share a :class:`StartBoard`:

- The worker that fits a candidate (the owner) has drawn every starting value of the fit before it calculates. It puts
  them on the board with the data and the compiled expression, and goes through them from the first on.
- An idle worker takes starts from the last on and writes the outcome of each back under its number.
- The owner asks for each start before it calculates it: it reads the outcome another worker left, waits for one that is
  being calculated, or calculates the start itself.

So the owner has the outcomes of the same starts in the same order as without a board, whoever calculated them, and the
fit is the same bit for bit.

CLAIMS. Start ``j`` of a worker's offer belongs to whoever holds the lock on byte ``j`` of that worker's file. These are
POSIX record locks (``fcntl.lockf``), because of three properties:

- They belong to the process, and the kernel releases them when it ends, however it ends. Waiting for the lock is thus
  waiting for the outcome OR for the end of the worker that calculates it: a start whose lock is free and that has no
  outcome is the owner's to calculate. (A lock from ``flock``, or an open-file-description lock, belongs to the open
  file, which every forked worker shares: all of them would hold it at once, and it would outlive any one of them.)
- Each byte is a lock of its own: two starts of one fit are two claims, whether two workers hold them or one.
- A process loses its locks on a file when it closes ANY descriptor of it. The files have no name and nothing here closes
  one, so this does not happen. If it did, a start would be calculated twice; a worker claims its start again before it
  writes the outcome, so a late one never reaches another offer.

A worker never waits while others may wait for it: only an owner waits, and only for a worker that calculates. What the
system gives no lock for is not shared: a worker without a place offers nothing, a fit that cannot be locked is not
offered, and the helpers of a call without a lock leave at once.
"""
from __future__ import annotations

import errno
import itertools
import mmap
import os
import pickle
import tempfile
import time
from contextlib import contextmanager
from typing import IO, Any, Callable, Iterator, Sequence

import numpy as np

try:
    import fcntl
except ImportError:   # Windows, which has no ``fork`` pools either
    fcntl = None  # type: ignore[assignment]

#: Seconds an offer stays with its owner before others take from it, and an idle worker's pause between two looks. Handing
#: a start over takes a few tenths of a millisecond, so a fit that is through before this is not worth sharing.
PATIENCE = 0.002

#: The least effort (:func:`flash_ansr.refine.fit_effort`) of a fit that is offered: a short expression with one or two
#: constants is through before anyone could help, and offering it would cost its worker a few per cent of the fit.
LEAST_EFFORT = 100

#: Seconds after which a helping worker leaves, to be queued again behind the jobs that others gave to the pool meanwhile.
TURN = 0.25


def _lock(file: IO[bytes], first: int, count: int = 1, *, wait: bool = False, shared: bool = False) -> bool:
    """Lock ``count`` bytes from ``first`` on for this process. False if it does not get them: another process holds one
    and ``wait`` is off, or the system gives no lock."""
    return _ask_for(file, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if wait else fcntl.LOCK_NB), first, count)


def _unlock(file: IO[bytes], first: int, count: int = 1) -> None:
    _ask_for(file, fcntl.LOCK_UN, first, count)


def _ask_for(file: IO[bytes], kind: int, first: int, count: int) -> bool:
    try:
        fcntl.lockf(file, kind, count, first)
    except OSError as error:
        if _from_a_handler(error):
            raise
        return False
    return True


def _write(file: IO[bytes], data: bytes, offset: int) -> int:
    """Write all of ``data`` and return its length."""
    if os.pwrite(file.fileno(), data, offset) != len(data):
        raise OSError(errno.ENOSPC, "the shared memory is full")
    return len(data)


def _from_a_handler(error: Exception) -> bool:
    """Whether a signal handler raised this OSError while we waited for the system, as a time limit does with
    TimeoutError: what the system itself answers carries an error number, and none of our calls can time out."""
    return isinstance(error, TimeoutError) or (isinstance(error, OSError) and error.errno is None)


class StartBoard:
    """The starts that the workers of one pool offer each other. Make it with :func:`open_board` before the pool is
    forked, let every worker :meth:`join`, and queue a :meth:`help` job per worker behind the candidates of a
    :meth:`call`, again for as long as it returns True."""

    def __init__(self, n_workers: int, n_starts: int) -> None:
        self.n_workers, self.n_starts = n_workers, n_starts
        record = np.dtype([('serial', np.int64), ('since', np.float64), ('effort', np.float64), ('size', np.int64),
                           ('open', np.bool_, (n_starts,)), ('outcome', np.int64, (n_starts,))])
        self._memory = mmap.mmap(-1, record.itemsize * n_workers)   # shared with every process forked from here on
        self._table: Any = np.frombuffer(self._memory, dtype=record)
        # One nameless file per worker: the offered fit, then room for the outcome of each start. Byte ``n_starts`` is
        # locked by the worker the file belongs to, for as long as it lives. The last file has a lock for each call.
        folder = '/dev/shm' if os.access('/dev/shm', os.W_OK) else None   # in memory where the system offers it
        self._files: list[IO[bytes]] = []
        try:
            self._files.extend(tempfile.TemporaryFile(dir=folder) for _ in range(n_workers + 1))
        except BaseException:
            self.close()
            raise
        self._call_numbers = itertools.count()
        self._seat: int | None = None
        self._loaded: tuple[Any, Any] = (None, None)   # a helping worker: the offer it read last

    def close(self) -> None:
        """Give the memory back (in the process that made the board, after its pool has ended)."""
        self._table = None
        self._memory.close()
        for file in self._files:
            file.close()

    # --- the process that hands out the candidates --------------------------------------------------------------------

    @contextmanager
    def call(self) -> Iterator[int]:
        """The number of a call for :meth:`help`. The helpers leave when this block ends, or the process with it."""
        number = next(self._call_numbers)
        _lock(self._files[-1], number)
        try:
            yield number
        finally:
            _unlock(self._files[-1], number)

    # --- a worker -----------------------------------------------------------------------------------------------------

    def join(self) -> None:
        """Make this process a worker of the board: from here on the fits it runs are offered to the others."""
        global _joined
        self._seat = next((seat for seat, file in enumerate(self._files[:-1]) if _lock(file, self.n_starts)), None)
        _joined = self

    @contextmanager
    def offer(self, job: Callable[[], Any], starts: Sequence[np.ndarray], *, effort: float,
              room: int) -> Iterator[Callable[[int], Any]]:
        """Offer the ``starts`` of ``job()`` while the block runs. Yields a function that gives the outcome of start ``j``
        from another worker, or None: then it is the caller's to calculate. Ask for the starts in their order.

        ``effort`` ranks the offer among those of the other workers, ``room`` is the space for one pickled outcome."""
        if self._seat is None or effort < LEAST_EFFORT or not 1 < len(starts) <= self.n_starts:
            yield lambda number: None
            return
        file, record = self._files[self._seat], self._table[self._seat]
        size = 0

        def outcome(number: int) -> Any:
            if not size:
                return None
            _lock(file, number, wait=True)   # until the worker that calculates it is through, or gone
            record['open'][number] = False
            length = int(record['outcome'][number])
            _unlock(file, number)
            return pickle.loads(os.pread(file.fileno(), length, size + number * room)) if length else None

        try:
            # A worker may still be at a start of an earlier fit that ended with an exception. This fit is then not shared.
            if _lock(file, 0, self.n_starts):
                try:
                    size = _write(file, pickle.dumps((job(), starts, room, np.geterr()), protocol=pickle.HIGHEST_PROTOCOL), 0)
                    record['serial'] += 1
                    record['size'], record['effort'], record['outcome'] = size, effort, 0
                    record['open'][:len(starts)] = True
                    record['since'] = time.monotonic()
                except (OSError, MemoryError) as error:   # no room for an offer
                    if _from_a_handler(error):
                        raise
                    os.ftruncate(file.fileno(), 0)
                finally:
                    _unlock(file, 0, self.n_starts)
            yield outcome
        finally:
            record['open'] = False
            os.ftruncate(file.fileno(), 0)

    def help(self, call: int, load: Callable[[Any], Callable[[np.ndarray], Any]]) -> bool:
        """Calculate starts that others offer until the ``call`` ends or this worker's turn is over (``TURN``). True
        after a turn: there may be more to do. ``load`` turns an offered job into the function that gives a start's
        outcome."""
        again, end = False, time.monotonic() + TURN
        try:
            while not (again or _lock(self._files[-1], call, shared=True)):
                if not self._take(load):
                    time.sleep(PATIENCE)
                again = time.monotonic() > end
        finally:
            # Whatever ends the help, the exception of a signal handler too: the process may live on, so no claim stays.
            for file in self._files[:-1]:
                _unlock(file, 0, self.n_starts)
            _unlock(self._files[-1], call)
            self._loaded = (None, None)
        return again

    def _take(self, load: Callable[[Any], Callable[[np.ndarray], Any]]) -> bool:
        """Calculate one offered start: the last of the offer with the most work left. False if there was none."""
        still_open = self._table['open'].copy()
        work = self._table['effort'] * still_open.sum(axis=1) * (self._table['since'] < time.monotonic() - PATIENCE)
        for seat in np.argsort(-work, kind='stable')[:np.count_nonzero(work)].tolist():
            for number in np.flatnonzero(still_open[seat])[::-1].tolist():
                if _lock(self._files[seat], number):
                    found = bool(self._table[seat]['open'][number])   # else it was taken since we looked
                    if found:
                        self._calculate(seat, number, load)
                    _unlock(self._files[seat], number)
                    if found:
                        return True
        return False

    def _calculate(self, seat: int, number: int, load: Callable[[Any], Callable[[np.ndarray], Any]]) -> None:
        """Calculate start ``number`` of the offer at ``seat``, which this process has claimed, and leave its outcome."""
        file, record = self._files[seat], self._table[seat]
        record['open'][number] = False
        serial, size = int(record['serial']), int(record['size'])
        try:
            if self._loaded[0] != (seat, serial):
                job, *rest = pickle.loads(os.pread(file.fileno(), size, 0))
                self._loaded = ((seat, serial), (load(job), *rest))
            function, starts, room, numpy_errors = self._loaded[1]
            with np.errstate(**numpy_errors):
                outcome = function(starts[number])
            data = pickle.dumps(outcome, protocol=pickle.HIGHEST_PROTOCOL)
            if len(data) <= room and _lock(file, number) and record['serial'] == serial:
                record['outcome'][number] = _write(file, data, size + number * room)
        except Exception as error:   # no outcome: the owner calculates this start itself and meets the exception there
            if _from_a_handler(error):
                raise


_joined: StartBoard | None = None   # in a worker: the board of its pool


def open_board(n_workers: int, n_starts: int) -> StartBoard | None:
    """A board for ``n_workers`` workers and fits of up to ``n_starts`` starts. None where there is nothing to share (one
    worker, one start), no ``fcntl`` or no room for the files: every worker then calculates its own starts."""
    if fcntl is None or n_workers < 2 or n_starts < 2:
        return None
    try:
        return StartBoard(n_workers, n_starts)
    except OSError as error:
        if _from_a_handler(error):
            raise
        return None


@contextmanager
def share_starts(job: Callable[[], Any], starts: Sequence[np.ndarray], *, effort: float,
                 room: int) -> Iterator[Callable[[int], Any]]:
    """:meth:`StartBoard.offer` on the board of this worker's pool. Without a board nothing is offered: every start is the
    caller's to calculate."""
    if _joined is None:
        yield lambda number: None
    else:
        with _joined.offer(job, starts, effort=effort, room=room) as outcome:
            yield outcome


def help_with_starts(call: int, load: Callable[[Any], Callable[[np.ndarray], Any]]) -> bool:
    """:meth:`StartBoard.help` on the board of this worker's pool."""
    return _joined is not None and _joined.help(call, load)
