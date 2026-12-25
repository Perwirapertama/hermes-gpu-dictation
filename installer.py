"""Downloads the engine in the background, so that choosing the provider is all the setup there is."""

from __future__ import annotations

import logging
import threading
import time

from .assets import InstallError
from .audio import SAMPLE_RATE
from .engine import Engine, EngineError

logger = logging.getLogger(__name__)

RETRY_AFTER = 300


def warm_up(engine: Engine, model: str) -> None:
    """Run once on a second of silence: the first run on a GPU also compiles its shaders."""
    engine.transcribe(bytes(SAMPLE_RATE * 4), model, warm_up=True)


class Installer:
    def __init__(self, engine: Engine) -> None:
        self.error = ""
        self.percent = 0
        self._engine = engine
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._retry_at = 0.0
        self._closed = False

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, model: str) -> None:
        """Begin unless a download runs already or has just failed."""
        with self._lock:
            if self._closed or self.running or time.monotonic() < self._retry_at:
                return
            self.error, self.percent = "", 0
            self._thread = threading.Thread(target=self._run, args=(model,), name="gpu-dictation-setup", daemon=True)
            self._thread.start()

    def _run(self, model: str) -> None:
        logger.info("Downloading the GPU Dictation engine and the %s model", model)
        try:
            total = sum(asset.size for asset in self._engine.store.missing(model)) or 1
            received: dict[str, int] = {}

            def progress(name: str, done: int, size: int) -> None:
                if self._closed:
                    raise InstallError("Hermes is closing.")
                received[name] = done
                self.percent = min(99, sum(received.values()) * 100 // total)

            self._engine.store.install(model, progress)
            warm_up(self._engine, model)
            logger.info("GPU Dictation is ready on %s", self._engine.device)
        except (InstallError, EngineError) as exc:
            self._failed(str(exc))
        except Exception as exc:
            logger.exception("GPU Dictation could not finish its setup")
            self._failed(str(exc))

    def _failed(self, message: str) -> None:
        self.error = message
        self._retry_at = time.monotonic() + RETRY_AFTER
        logger.warning("GPU Dictation setup failed, next attempt in %d s: %s", RETRY_AFTER, message)

    def close(self) -> None:
        self._closed = True
