# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deliver worker callbacks through owned QObject slots on the GUI thread."""

import atexit
import logging
import os
import sys
import time
import weakref
from functools import cache

from PySide6 import QtCore
from PySide6.QtCore import QCoreApplication, QObject, Qt, Slot

logger = logging.getLogger(__name__)

# How long quitting the application waits for the workers, all together. One
# SCF step can take minutes, so this cannot cover every case.
_QUIT_WAIT_S = 5.0
_guarded = weakref.WeakSet()
_quit_app = None  # the application whose aboutToQuit this module follows
_outlasting = []  # keeps these threads from being garbage collected


def guard_quit(worker):
    """Quitting the application while worker runs stops it instead of
    destroying a running QThread, which aborts the process."""
    global _quit_app
    app = QCoreApplication.instance()
    # Per module: a reloaded plugin has its own workers to stop.
    if app is not None and app is not _quit_app:
        _quit_app = app
        app.aboutToQuit.connect(_stop_workers)
    _guarded.add(worker)


def _running_workers():
    from shiboken6 import isValid

    return [w for w in _guarded if isValid(w) and w.isRunning()]


def _stop_workers():
    running = _running_workers()
    for worker in running:
        worker._stop_requested = True
        stream = getattr(worker, "_stream", None)
        if stream is not None:
            stream.close()  # only sets a flag
    deadline = time.monotonic() + _QUIT_WAIT_S
    for worker in running:
        if not worker.wait(max(0, int(1000 * (deadline - time.monotonic())))):
            _outlasting.append(worker)
    if _outlasting:
        # Never terminate(): the thread may hold the GIL or a lock.
        logger.warning("a calculation step did not end in time; quitting anyway")
        atexit.register(_exit_around_workers)


def _exit_around_workers():
    """End the process without destroying the running threads: PySide's
    exit handler deletes every QObject, and Python's finalization cannot stop
    a thread that is inside a C++ one. The other exit handlers still run."""
    atexit.unregister(_exit_around_workers)
    if not _running_workers():
        return
    atexit.unregister(getattr(QtCore, "__moduleShutdown", None))
    try:
        atexit._run_exitfuncs()
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:  # a windowed application has none
                stream.flush()
    finally:
        os._exit(0)


@cache
def _receiver_type(signature):
    class CallbackReceiver(QObject):
        def __init__(self, owner, callback):
            super().__init__(owner)
            self._callback = callback

        @Slot(*signature)
        def dispatch(self, *args):
            self._callback(*args)

    return CallbackReceiver


def connect_queued(signal, callback, owner=None, signature=(), cleanup=()):
    """Route a callback through a GUI-owned typed slot until terminal cleanup."""
    if owner is None:
        owner = QCoreApplication.instance()
    if owner is None:
        raise RuntimeError("Worker callbacks require a running Qt application")
    receiver = _receiver_type(tuple(signature))(owner, callback)
    signal.connect(receiver.dispatch, Qt.ConnectionType.QueuedConnection)
    for terminal in cleanup:
        terminal.connect(receiver.deleteLater, Qt.ConnectionType.QueuedConnection)
    return receiver
