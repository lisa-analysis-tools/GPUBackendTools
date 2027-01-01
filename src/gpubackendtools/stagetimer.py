"""How long the named stages of a computation take.

Put :func:`stage` around the parts of the code that are of interest. Stages nest: a stage that
opens inside another one belongs to it. One switch, :func:`set_mode`, serves the whole process:

- ``"off"``: nothing is measured. A stage costs about as much as a function call.
- ``"on"``: the time that passes on the host. It costs next to nothing, but a GPU works while
  the host goes on: the time of a kernel then counts for the stage in which somebody waits for
  its result.
- ``"exact"``: every stage waits for the GPUs when it opens and when it closes, so that it
  carries the time of its own kernels. The computation is slower; the results are the same.

The backends that were loaded (:mod:`gpubackendtools.gpubackendtools`) do the waiting, each in
its own way. A process that uses several GPUs has to name them once with :func:`set_devices`.

:func:`report` gives the times as a table and :func:`summary` as a small dictionary. When the
switch was on, the table is also printed when the process ends.

:class:`StageTimer` is for one piece of work that always reports its times, such as one proposal
of a sampler.

This module started as the stage timer that Maria Rosell wrote for the TDI-on-the-fly response of
lisatools.

Example:
    >>> from gpubackendtools.stagetimer import report, set_mode, stage
    >>> set_mode("on")
    >>> with stage("likelihood"):
    ...     with stage("response"):
    ...         pass
    >>> "response" in report()
    True
    >>> set_mode("off")
"""

from __future__ import annotations

import atexit
import os
import signal
import sys
import threading
import time
import typing

from .globals import Globals
from .gpubackendtools import Backend

__all__ = [
    "MODES",
    "StageTimer",
    "add",
    "get_mode",
    "report",
    "report_on_sigterm",
    "reset",
    "set_devices",
    "set_first_mode",
    "set_mode",
    "stage",
    "summary",
    "wait",
]

MODES = ("off", "on", "exact")

_on: typing.Optional[bool] = None  # None: nobody has set the switch yet
_exact = False
_first_mode: typing.Optional[typing.Callable[[], str]] = None
_devices: typing.Optional[typing.Tuple[int, ...]] = None
_prints_at_exit = False


def set_mode(mode: str) -> None:
    """Set the switch of the process to ``"off"``, ``"on"`` or ``"exact"``.

    It can change at any time. A stage that is open then is still counted.

    Raises:
        ValueError: For any other value.
    """
    global _on, _exact, _prints_at_exit
    if mode not in MODES:
        raise ValueError(f"the stage timing is one of {', '.join(MODES)}, not {mode!r}")
    _on, _exact = mode != "off", mode == "exact"
    if _on:
        _trees.modes.add(mode)
    if _on and not _prints_at_exit:
        _prints_at_exit = True
        atexit.register(_print_report)


def get_mode() -> str:
    """The value of the switch: ``"off"``, ``"on"`` or ``"exact"``."""
    if _on is None:
        set_mode(_first_mode() if _first_mode is not None else "off")
    return "exact" if _exact else "on" if _on else "off"


def set_first_mode(function: typing.Callable[[], str]) -> None:
    """Say where the value of the switch comes from when nobody has set it.

    ``function`` is called once, by the first stage that opens, and not here: a package can read
    its settings at that time. Without it the switch is off.
    """
    global _first_mode
    _first_mode = function


def set_devices(devices: typing.Optional[typing.Sequence[int]]) -> None:
    """Name the GPUs that ``"exact"`` waits for: all those that this process uses.

    Args:
        devices: Device numbers, as CUDA counts them in this process. ``None`` (the value at
            the start): the current device.
    """
    global _devices
    _devices = tuple(int(d) for d in devices) if devices else None


def wait() -> None:
    """Wait until the hardware has done all the work of this process, on every loaded backend."""
    done = set()
    for backend in Globals().backends_manager.loaded_backends:
        method = type(backend).synchronize
        # the CUDA backends of several packages stand for the same GPUs
        if method is Backend.synchronize or method in done:
            continue
        done.add(method)
        backend.synchronize(_devices)


class _Node:
    """One stage at one place of the tree."""

    __slots__ = ("seconds", "calls", "inside", "added")

    def __init__(self):
        self.seconds = 0.0
        self.calls = 0
        self.inside: typing.Dict[str, _Node] = {}
        self.added: typing.Dict[str, typing.List] = {}  # name -> [seconds, calls]


class _Trees:
    """The stages of the main thread, and those of all the others together."""

    def __init__(self):
        self.main, self.others = _Node(), _Node()
        self.modes = {get_mode()} if _on else set()  # how they were measured


_lock = threading.RLock()  # a signal handler can come while its own thread holds it
_trees = _Trees()
_here = threading.local()  # .node: the open stage of this thread


def _open_node() -> _Node:
    """The open stage of this thread, or the root when none is open."""
    node = getattr(_here, "node", None)
    if node is not None:
        return node
    if threading.get_ident() == threading.main_thread().ident:
        return _trees.main
    return _trees.others


class _Nothing:
    """What :func:`stage` gives when the switch is off."""

    __slots__ = ()
    seconds = 0.0

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        return False


_NOTHING = _Nothing()


class _Stage:
    """An open stage, for the tree of the process, a :class:`StageTimer` or both."""

    __slots__ = ("name", "timer", "node", "outer", "start", "seconds")

    def __init__(self, name: str, timer: typing.Optional[StageTimer] = None):
        self.name, self.timer = name, timer
        self.node = self.outer = None
        self.seconds = 0.0

    def __enter__(self):
        if _on:  # a StageTimer measures without it, too
            if _exact:
                wait()
            self.outer = getattr(_here, "node", None)
            place = _open_node()
            with _lock:
                self.node = place.inside.get(self.name)
                if self.node is None:
                    self.node = place.inside[self.name] = _Node()
            _here.node = self.node
        self.start = time.perf_counter()
        return self

    def __exit__(self, kind, error, trace):
        node = self.node
        try:
            # after an error the time is of no use, and the wait could hide the error
            if _exact and kind is None and node is not None:
                wait()
        finally:
            self.seconds = seconds = time.perf_counter() - self.start
            if node is not None:
                _here.node = self.outer
            with _lock:
                if node is not None:
                    node.seconds += seconds
                    node.calls += 1
                if self.timer is not None:
                    stages = self.timer.stages
                    stages[self.name] = stages.get(self.name, 0.0) + seconds
        return False


def stage(name: str):
    """Measure the block that follows: ``with stage("name"): ...``.

    The time is added to what the same name has at the same place, that is, inside the same open
    stages. A stage that another thread opens does not belong to the open stages of the main
    thread. An exception goes through; the time until then counts.

    Args:
        name: Name of the stage.

    Returns:
        A context manager. Its attribute ``seconds`` is the time of this block once it is closed,
        and 0 when the switch is off.

    Example:
        >>> from gpubackendtools.stagetimer import stage
        >>> with stage("fft"):
        ...     x = sum(range(10))
    """
    if not _on and (_on is not None or get_mode() == "off"):
        return _NOTHING
    return _Stage(name)


def add(name: str, seconds: float, calls: int = 1) -> None:
    """Add a time that was measured in another way, at the place of the open stage.

    Such a time can overlap the stages next to it, so that the tables show it with a ``+`` and
    leave it out of the sums. Nothing happens when the switch is off.
    """
    if get_mode() == "off":
        return
    place = _open_node()
    with _lock:
        entry = place.added.setdefault(name, [0.0, 0])
        entry[0] += float(seconds)
        entry[1] += int(calls)


def reset() -> None:
    """Forget all times. A stage that is open is not counted any more."""
    global _trees
    with _lock:
        _trees = _Trees()


def summary() -> typing.Dict[str, typing.Tuple[float, int]]:
    """The times as a dictionary: ``{"outer/inner": (seconds, calls)}``.

    The stages of threads other than the main one begin with ``(threads)/``. A time from
    :func:`add` has a ``+`` before its own name.
    """
    out: typing.Dict[str, typing.Tuple[float, int]] = {}

    def put(path, seconds, calls):
        before = out.get(path, (0.0, 0))
        out[path] = (before[0] + seconds, before[1] + calls)

    def walk(node, path):
        for name, inner in node.inside.items():
            if inner.calls:
                put(path + name, inner.seconds, inner.calls)
            walk(inner, path + name + "/")
        for name, (seconds, calls) in node.added.items():
            put(path + "+" + name, seconds, calls)

    with _lock:
        walk(_trees.main, "")
        walk(_trees.others, "(threads)/")
    return out


def report() -> str:
    """The times as a table, with every stage below the one that it belongs to.

    The stages of one level are in the order of their time. "(rest)" is the time of a stage that
    is in none of the stages below it. The share is that of the whole table.

    Returns:
        str: The table, or one line when there is nothing to show.
    """
    lines = []

    def row(depth, name, seconds, calls, whole):
        share = 100 * seconds / whole if whole else 0.0
        count, each = (f"{calls:9d}", f"{seconds / calls:11.5f}") if calls else (" " * 9, " " * 11)
        lines.append(f"{seconds:12.3f} {share:6.1f} % {count} {each}  {'  ' * depth}{name}")

    def walk(node, depth, whole):
        inside = sorted(node.inside.items(), key=lambda item: -item[1].seconds)
        for name, inner in inside:
            row(depth, name, inner.seconds, inner.calls, whole)
            walk(inner, depth + 1, whole)
        if inside and depth:
            row(depth, "(rest)", node.seconds - sum(i.seconds for _, i in inside), 0, whole)
        for name, (seconds, calls) in sorted(node.added.items(), key=lambda item: -item[1][0]):
            row(depth, "+ " + name, seconds, calls, whole)

    with _lock:
        for title, tree in (("", _trees.main), ("in other threads:", _trees.others)):
            if tree.inside or tree.added:
                if title:
                    lines.append(title)
                whole = sum(i.seconds for i in tree.inside.values()) or sum(
                    seconds for seconds, _ in tree.added.values()
                )
                walk(tree, 0, whole)
    if not lines:
        return f"stage timing: nothing was measured (the switch is {get_mode()!r})"
    if _trees.modes == {"exact"}:
        how = "with a wait for the GPUs at every stage"
    elif "exact" in _trees.modes:
        how = "partly with a wait for the GPUs, partly on the host alone"
    else:
        how = "on the host, without a wait for the GPUs"
    head = f"{'seconds':>12s} {'share':>8s} {'calls':>9s} {'each':>11s}  stage"
    return "\n".join([f"stage timing: seconds {how}", head, *lines])


def _print_report() -> None:
    """Print :func:`report` if something was measured."""
    if _trees.main.inside or _trees.main.added or _trees.others.inside or _trees.others.added:
        sys.stdout.write("\n" + report() + "\n")
        sys.stdout.flush()


def _report_and_stop(number, frame) -> None:
    """Print the table, then let the signal do what it does without a handler."""
    _print_report()
    signal.signal(number, signal.SIG_DFL)
    os.kill(os.getpid(), number)


def report_on_sigterm() -> bool:
    """Print the table also when the process is told to stop, as at the time limit of a queue.

    For a script. Not for a process that can be stopped while it waits in compiled code, such as
    a rank of an MPI run: Python can call a handler only after that code has returned.

    Returns:
        bool: Whether it was possible: from the main thread, and with no other handler there.
    """
    if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
        return False
    try:
        signal.signal(signal.SIGTERM, _report_and_stop)
    except ValueError:  # not in the main thread
        return False
    return True


class StageTimer:
    """The times of one piece of work, by the name of the stage.

    It always measures, whatever the switch says. With the switch on, its stages are part of the
    tree of the process as well, and with ``"exact"`` they wait for the GPUs.

    Attributes:
        stages (dict): ``{name: seconds}``. A name that is used at several places has one entry.
        counts (dict): ``{name: number}``, whatever the work wants to count.

    Example:
        >>> from gpubackendtools.stagetimer import StageTimer
        >>> timer = StageTimer()
        >>> with timer.stage("draw"):
        ...     timer.count("sources", 3)
        >>> timer.counts
        {'sources': 3}
    """

    __slots__ = ("stages", "counts")

    def __init__(self):
        get_mode()  # from here on the switch has a value
        self.stages: typing.Dict[str, float] = {}
        self.counts: typing.Dict[str, int] = {}

    def stage(self, name: str) -> _Stage:
        """Measure the block that follows: ``with timer.stage("name"): ...``."""
        return _Stage(name, self)

    def start(self) -> float:
        """The time now, for :meth:`stop`: a stage that does not fit into a ``with`` block."""
        if _exact:
            wait()
        return time.perf_counter()

    def stop(self, name: str, start: float) -> float:
        """Add the time since ``start``, which :meth:`start` gave, to the stage ``name``.

        Returns:
            float: The time now: the ``start`` of a stage that follows at once.
        """
        if _exact:
            wait()
        now = time.perf_counter()
        self.add(name, now - start)
        return now

    def add(self, name: str, seconds: float) -> None:
        """Add ``seconds`` to the stage ``name``. In the tree it counts as with :func:`add`."""
        with _lock:
            self.stages[name] = self.stages.get(name, 0.0) + float(seconds)
        if _on:
            add(name, seconds)

    def count(self, name: str, n: int = 1) -> None:
        """Add ``n`` to the counter ``name``."""
        with _lock:
            self.counts[name] = self.counts.get(name, 0) + int(n)

    def snapshot(self) -> typing.Dict[str, typing.Dict]:
        """A copy of :attr:`stages` and :attr:`counts`, to send to another process."""
        return {"stages": dict(self.stages), "counts": dict(self.counts)}

    def line(self, total: float, top: typing.Optional[typing.Container[str]] = None) -> str:
        """All times and counters in one line for a log, the longest stage first.

        Args:
            total: The time of the whole piece of work, in seconds.
            top: The stages that are in no other one. Only they count for ``tracked``.
                Default ``None``: all.

        Returns:
            str: ``"total=..s tracked=..s untracked=..s | stage=..s ... | counter=n ..."``.
        """
        tracked = sum(v for k, v in self.stages.items() if top is None or k in top)
        stages = " ".join(
            f"{k}={v:.3f}s" for k, v in sorted(self.stages.items(), key=lambda item: -item[1])
        )
        counts = " ".join(f"{k}={v}" for k, v in sorted(self.counts.items()))
        return (
            f"total={total:.3f}s tracked={tracked:.3f}s "
            f"untracked={max(total - tracked, 0.0):.3f}s | {stages}"
            + (f" | {counts}" if counts else "")
        )
