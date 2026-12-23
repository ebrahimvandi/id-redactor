"""Pause, stop and skip requests for a running redaction, and per-file status back to the window."""
from __future__ import annotations

import threading
from typing import Callable, Iterable, Optional


class RunInterrupt(BaseException):
    """The user wants something else. Like KeyboardInterrupt this is no Exception, so the
    "one bad file must not spoil the run" handlers can never swallow it."""


class Stopped(RunInterrupt):
    pass


class SkipFile(RunInterrupt):
    pass


class RunControl:
    """Shared by the window (which calls pause/stop/skip...) and the thread doing the work
    (which calls checkpoint between pages and steps, and emit to say what it is doing).

    ``on_event(doc_id, status, info)`` is called on the working thread. doc_id is None for the run itself.
    File status: reading, read, redacting, checking, early, saved, done, unchecked, held, skipped, error.
    Run status: files, paused, resumed, cross, final, report, stopped."""

    def __init__(self, on_event: Optional[Callable[[Optional[str], str, dict], None]] = None,
                 skip: Iterable[str] = (), skip_check: Iterable[str] = ()):
        self.skip = set(skip)               # doc_ids to leave out
        self.skip_check = set(skip_check)   # doc_ids whose slow second read is not wanted
        self._on_event = on_event
        self._go = threading.Event()
        self._go.set()
        self._stop = threading.Event()

    # ---- called by the window
    def pause(self) -> None:
        self._go.clear()

    def resume(self) -> None:
        self._go.set()

    def stop(self) -> None:
        self._stop.set()
        self._go.set()      # a paused run must wake up to stop

    @property
    def paused(self) -> bool:
        return not self._go.is_set()

    # ---- called by the working thread
    def checkpoint(self, doc_id: Optional[str] = None) -> None:
        """Wait here while paused; leave the run (Stopped) or this file (SkipFile) if asked to."""
        if self.paused:
            self.emit(None, "paused")
            self._go.wait()
            if not self._stop.is_set():
                self.emit(None, "resumed")
        if self._stop.is_set():
            raise Stopped
        if doc_id is not None and doc_id in self.skip:
            raise SkipFile

    def emit(self, doc_id: Optional[str], status: str, **info) -> None:
        if self._on_event:
            self._on_event(doc_id, status, info)
