"""Words while the user is still speaking, for recordings of any length."""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from array import array
from collections.abc import Callable
from typing import Any

from hermes_sdk.providers import TranscriptionStreamSession

from .engine import EngineError, join

logger = logging.getLogger(__name__)

SAMPLE_BYTES = 4
SECOND = 16000 * SAMPLE_BYTES
INTERVAL = 0.7
# Whisper punctuates a short recording best in one go. If that takes longer than this many seconds,
# only the last part is transcribed again: nobody has to wait, and long recordings come out better.
LONGEST_FINAL_RUN = 2

# (audio, language, live) -> the engine's reply
Recognize = Callable[[bytes, "str | None", bool], dict]


class LiveSession(TranscriptionStreamSession):
    """Transcribes the end of the recording again and again.

    Once the speech no longer fits Whisper's window, everything up to a pause is kept as it is, so an
    update costs the same after five minutes as after thirty seconds. Hermes drops a cancelled session
    without telling it; no thread may therefore outlive the audio that started it.
    """

    def __init__(self, recognize: Recognize, language: str | None, provider: str) -> None:
        self._recognize = recognize
        self._language = language
        self._spoken_language = language
        self._provider = provider
        self._audio = bytearray()
        self._kept: list[str] = []
        self._kept_until = 0
        self._partial = ""
        self._thread: threading.Thread | None = None
        self._next_run = 0.0
        self._run_seconds = 0.0
        self._error = ""

    def push_audio(self, chunk: bytes) -> None:
        samples = array("h")
        samples.frombytes(chunk[: len(chunk) // 2 * 2])
        self._audio += array("f", (sample / 32768 for sample in samples)).tobytes()
        waiting = self._error or (self._thread and self._thread.is_alive()) or time.monotonic() < self._next_run
        if not waiting and len(self._audio) - self._kept_until >= SECOND // 2:
            context = contextvars.copy_context()
            self._thread = threading.Thread(target=context.run, args=(self._update,), name="gpu-dictation-live")
            self._thread.daemon = True
            self._thread.start()

    def partial_transcript(self) -> str:
        return self._partial

    def _update(self) -> None:
        try:
            self._transcribe_end()
        except Exception as exc:
            if not isinstance(exc, EngineError):
                logger.exception("Live dictation failed")
            self._error = str(exc)
        self._next_run = time.monotonic() + INTERVAL

    def _transcribe_end(self, live: bool = True) -> None:
        start, audio = self._kept_until, bytes(self._audio[self._kept_until :])
        started = time.monotonic()
        reply = self._recognize(audio, self._spoken_language, live)
        self._run_seconds = time.monotonic() - started
        parts = reply["parts"]
        for part in parts[:-1]:
            self._kept.append(part["text"])
            self._kept_until = start + part["end"] * SAMPLE_BYTES
            self._spoken_language = reply["language"]
        if not parts:
            # Forget silence, but not the beginning of a word.
            self._kept_until = max(start, start + len(audio) - SECOND)
        self._partial = join([*self._kept, *(part["text"] for part in parts[-1:])], reply["language"])

    def finalize(self) -> dict[str, Any]:
        if self._thread:
            self._thread.join()
        if not self._audio:
            return {"success": True, "transcript": "", "provider": self._provider}
        try:
            if self._error:
                raise EngineError(self._error)
            windows = len(self._audio) / (30 * SECOND) + 1
            if windows * self._run_seconds <= LONGEST_FINAL_RUN:
                reply = self._recognize(bytes(self._audio), self._language, False)
                text = join([part["text"] for part in reply["parts"]], reply["language"])
            else:
                self._transcribe_end(live=False)
                text = self._partial
        except Exception as exc:  # Hermes then transcribes its own recording.
            return {"success": False, "transcript": "", "error": str(exc), "provider": self._provider}
        return {"success": True, "transcript": text, "provider": self._provider}
