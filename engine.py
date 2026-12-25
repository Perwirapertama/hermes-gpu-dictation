"""Starts, feeds and stops the worker process that holds the model."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .assets import Store

logger = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("worker.py")
BYTES_PER_SECOND = 16000 * 4
START_TIMEOUT = 180
# The first run on a GPU also compiles its shaders, and a slow CPU needs longer than the recording lasts.
RUN_TIMEOUT, RUN_TIMEOUT_PER_SECOND = 120, 6
# The worker needs none of Hermes's other variables, which can hold API keys.
KEPT_VARIABLES = (
    "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "LANG", "LC_ALL", "LD_LIBRARY_PATH",
    "XDG_CACHE_HOME", "XDG_DATA_DIRS", "XDG_RUNTIME_DIR", "VK_ICD_FILENAMES", "VK_DRIVER_FILES",
)  # fmt: skip


# Whisper's codes for languages that put no spaces between words.
WITHOUT_SPACES = {"zh", "yue", "ja", "th", "lo", "my", "km"}


def join(texts: list[str], language: str | None) -> str:
    return ("" if language in WITHOUT_SPACES else " ").join(filter(None, texts))


class EngineError(Exception):
    """A transcription problem with a message meant for the user."""


class WorkerDied(Exception):
    pass


class Worker:
    def __init__(self, arguments: list[str], log: Path) -> None:
        environment = {name: value for name in KEPT_VARIABLES if (value := os.environ.get(name))}
        with log.open("wb") as errors:
            self._process = subprocess.Popen(
                [sys.executable, "-I", str(WORKER), *arguments],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                env=environment,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    @property
    def alive(self) -> bool:
        return self._process.poll() is None

    def send(self, header: dict, body: bytes) -> None:
        try:
            self._process.stdin.write(json.dumps(header).encode() + b"\n" + body)
            self._process.stdin.flush()
        except OSError as exc:
            raise WorkerDied(str(exc)) from exc

    def receive(self, timeout: float) -> dict:
        watchdog = threading.Timer(timeout, self._process.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            line = self._process.stdout.readline()
        finally:
            watchdog.cancel()
        if not line.endswith(b"\n"):
            raise WorkerDied(f"exit code {self._process.wait()}")
        return json.loads(line)

    def stop(self) -> None:
        self._process.kill()
        self._process.wait()
        for pipe in (self._process.stdin, self._process.stdout):
            try:
                pipe.close()
            except OSError:
                pass


class Engine:
    """One model in one worker. Calls from several threads wait for each other."""

    def __init__(self, store: Store, options: Callable[[], tuple[str, float]]) -> None:
        self.store = store
        self.device = self.device_type = ""
        self._options = options
        self._lock = threading.Lock()
        self._worker: Worker | None = None
        self._loaded: tuple[str, str] | None = None
        self._timer: threading.Timer | None = None
        self._last_use = 0.0

    @property
    def log(self) -> Path:
        return self.store.root / "engine.log"

    def devices(self) -> list[dict]:
        worker = Worker([str(self.store.engine), "devices"], self.store.root / "devices.log")
        try:
            return worker.receive(START_TIMEOUT)["devices"]
        except WorkerDied as exc:
            raise EngineError(f"The speech engine does not start ({exc}).") from exc
        finally:
            worker.stop()

    def transcribe(
        self,
        audio: bytes,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        *,
        warm_up: bool = False,
    ) -> str:
        reply = self.request(audio, model, language, prompt, warm_up=warm_up)
        return join([part["text"] for part in reply["parts"]], reply["language"])

    def request(
        self,
        audio: bytes,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        *,
        warm_up: bool = False,
        live: bool = False,
    ) -> dict:
        """The recognized `parts`, each with its `text` and the sample where it ends, and the `language`.

        `live` splits the audio into parts of at most one Whisper window."""
        request = {"bytes": len(audio), "language": language, "prompt": prompt, "warm_up": warm_up, "live": live}
        with self._lock:
            device, idle_seconds = self._options()
            try:
                return self._run(model, device, request, audio)
            except WorkerDied as exc:
                self._stop()
                if device == "cpu":
                    raise EngineError(f"The speech engine stopped ({exc}). Details: {self.log}") from exc
                logger.warning("Dictation on the GPU failed (%s); using the CPU for now", exc)
                return self._run_on_cpu(model, device, request, audio)
            finally:
                self._stop_when_idle(idle_seconds)

    def _run_on_cpu(self, model: str, device: str, request: dict, audio: bytes) -> dict:
        try:
            self._start(model, "cpu")
            # Keep this worker for the configured device until it is unloaded; then the GPU gets another try.
            self._loaded = (model, device)
            return self._run(model, device, request, audio)
        except WorkerDied as exc:
            self._stop()
            raise EngineError(f"The speech engine stopped ({exc}). Details: {self.log}") from exc

    def _run(self, model: str, device: str, request: dict, audio: bytes) -> dict:
        if self._loaded != (model, device) or not self._worker.alive:
            self._start(model, device)
        self._worker.send(request, audio)
        seconds = len(audio) / BYTES_PER_SECOND
        reply = self._worker.receive(RUN_TIMEOUT + RUN_TIMEOUT_PER_SECOND * seconds)
        if error := reply.get("error"):
            raise EngineError(error)
        return reply

    def _start(self, model: str, device: str) -> None:
        self._stop()
        store = self.store
        started = time.monotonic()
        self._worker = Worker(
            [str(store.engine), "serve", str(store.model(model)), str(store.vad), device], self.log
        )
        ready = self._worker.receive(START_TIMEOUT)
        if error := ready.get("error"):
            self._stop()
            raise EngineError(error)
        self._loaded = (model, device)
        self.device, self.device_type = ready["device"], ready["type"]
        logger.info("Loaded %s on %s in %.1f s", model, self.device, time.monotonic() - started)

    def _stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
        self._worker = self._loaded = None

    def _stop_when_idle(self, seconds: float) -> None:
        self._last_use = time.monotonic()
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._worker is not None and seconds > 0:
            self._timer = threading.Timer(seconds, self._unload, (self._last_use,))
            self._timer.daemon = True
            self._timer.start()

    def _unload(self, last_use: float) -> None:
        with self._lock:
            # A call that held the lock until now has used the model since this timer started.
            if self._worker is not None and self._last_use == last_use:
                self._stop()
                logger.info("Unloaded the idle dictation model")

    def close(self) -> None:
        with self._lock:
            self._stop_when_idle(0)
            self._stop()
