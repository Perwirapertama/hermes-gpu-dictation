"""Pinned downloads: the official transcribe.cpp wheels and its Whisper models."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ENGINE_VERSION = "0.6.0"
CHUNK = 1024 * 1024

Progress = Callable[[str, int, int], None]


class InstallError(Exception):
    """An installation problem with a message meant for the user."""


@dataclass(frozen=True)
class Asset:
    url: str
    sha256: str
    size: int

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]


BINDINGS = Asset(
    "https://files.pythonhosted.org/packages/a0/92/2350316ca99dde116d9e596161ad06df46899e982db027a5da379b22cb34/transcribe_cpp-0.6.0-py3-none-any.whl",
    "332a5bd73a62b6d63d6b2f06e4b52d9b3c2322de3674ba34609e75947cfae6b1",
    53215,
)

NATIVE = {
    ("win32", "amd64"): Asset(
        "https://files.pythonhosted.org/packages/c1/f5/ec28c26e2b922bf108620beff7526b222820f6ed9608ab3216de38f7cb8f/transcribe_cpp_native-0.6.0-py3-none-win_amd64.whl",
        "962831b15077339d2b2fbf3a70d8ade163e67941577f5ffbee3797e5a7d20d4f",
        18283895,
    ),
    ("linux", "x86_64"): Asset(
        "https://files.pythonhosted.org/packages/dd/91/ef1aaf3a0c59aab00cee9c0c7fc86491684b0d2a8f290a9a9fb9b34eed43/transcribe_cpp_native-0.6.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        "3e3bad2ba39de3ba6ebd3e9bee2a7a8bc50cf90e016394ba5be4d9703af90fbb",
        22884839,
    ),
    ("linux", "aarch64"): Asset(
        "https://files.pythonhosted.org/packages/17/b6/905482118cf5a6ea1a26fd59ef6aa3aa80f12b9d0e30ca9e08ab2aa04557/transcribe_cpp_native-0.6.0-py3-none-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
        "31e6657b3d9f10c2feb9a2b5988f08dda54ffd6c055c583bce774ab9ebc5f789",
        18510152,
    ),
    ("darwin", "arm64"): Asset(
        "https://files.pythonhosted.org/packages/83/61/045b4540cae41707f09c71b584cf2dfcca9662b874f48fe8ce8a082fba6d/transcribe_cpp_native-0.6.0-py3-none-macosx_11_0_arm64.whl",
        "cd55e62b8f164acb44d2a097c1b45ae919d37d819f2b6d86150b08bef44595f8",
        2838179,
    ),
}

MODELS = {
    "turbo": Asset(
        "https://huggingface.co/handy-computer/whisper-large-v3-turbo-gguf/resolve/18ada752005f5fddef499256f9a458d0b37a203a/whisper-large-v3-turbo-Q8_0.gguf",
        "257aa7ec9121c22c167d5e2c49e3e76b4ba0e6e27ebc13074eba0a80f8190220",
        886381728,
    ),
    "small": Asset(
        "https://huggingface.co/handy-computer/whisper-small-gguf/resolve/4afdc7942ecf1997f359deae48a63506b062eac4/whisper-small-Q8_0.gguf",
        "9b9c8811bbcc82a7766f0fb0925614bdacb0923b2cc630daeac17108b655b860",
        269751136,
    ),
    "base": Asset(
        "https://huggingface.co/handy-computer/whisper-base-gguf/resolve/42fcd2077de47c36d779309e0e91b76ec620f56d/whisper-base-Q8_0.gguf",
        "81c069428bc8a24551a8169cf31cf09bcfd9d4cf50389ae281323c9aa9648c81",
        84962880,
    ),
}

VAD = Asset(
    "https://huggingface.co/handy-computer/silero-vad-v6.2-gguf/resolve/a9b2d61c20ae4ddf3644edb34969e8185a485448/silero-vad-v6.2-F32.gguf",
    "0d871a800c420fdd5d1b17a3aea4296d1c39608f0ff4a9295eb76457eb1c88e6",
    1241056,
)


def native_wheel() -> Asset | None:
    """The engine build for this computer, or None when there is none."""
    return NATIVE.get((sys.platform, platform.machine().lower()))


class Store:
    """The engine and models under the plugin's data folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.engine = root / f"engine-{ENGINE_VERSION}"
        self.vad = root / "models" / VAD.name

    def model(self, name: str) -> Path:
        return self.root / "models" / MODELS[name].name

    def has_model(self, name: str) -> bool:
        return self.model(name).is_file()

    @property
    def has_engine(self) -> bool:
        return self.engine.is_dir() and self.vad.is_file()

    def missing(self, model: str) -> list[Asset]:
        native = native_wheel()
        if native is None:
            raise InstallError(f"There is no engine build for {sys.platform} on {platform.machine()}.")
        wanted = [] if self.engine.is_dir() else [BINDINGS, native]
        wanted += [asset for asset in (VAD, MODELS[model]) if not (self.root / "models" / asset.name).is_file()]
        return wanted

    def install(self, model: str, progress: Progress = lambda name, done, total: None) -> None:
        """Download what is missing. Nothing is put in place before its SHA-256 has been checked."""
        if not self.missing(model):
            return
        try:
            (self.root / "models").mkdir(parents=True, exist_ok=True)
            with _only_one(self.root / "download.lock"):
                self._install(self.missing(model), progress)
        except (OSError, zipfile.BadZipFile) as exc:
            raise InstallError(f"Installation failed: {exc}") from exc

    def _install(self, wanted: list[Asset], progress: Progress) -> None:
        for leftover in self.root.glob("download-*"):
            shutil.rmtree(leftover, ignore_errors=True)
        if wanted:
            # Wheels unpack to about four times their size.
            needed = sum(a.size * (5 if a.name.endswith(".whl") else 1) for a in wanted)
            if shutil.disk_usage(self.root).free < needed:
                raise InstallError(f"Not enough free disk space: about {needed // 1_000_000} MB is needed.")
            with tempfile.TemporaryDirectory(prefix="download-", dir=self.root) as temporary:
                work = Path(temporary)
                unpacked = work / "engine"
                for asset in wanted:
                    _download(asset, work / asset.name, progress)
                    if asset.name.endswith(".whl"):
                        with zipfile.ZipFile(work / asset.name) as wheel:
                            wheel.extractall(unpacked)
                    else:
                        os.replace(work / asset.name, self.root / "models" / asset.name)
                if unpacked.exists():
                    os.replace(unpacked, self.engine)
                    self._remove_old_engines()

    def _remove_old_engines(self) -> None:
        for folder in self.root.glob("engine-*"):
            if folder != self.engine:
                shutil.rmtree(folder, ignore_errors=True)

    def remove(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root)


@contextmanager
def _only_one(path: Path) -> Iterator[None]:
    """Wait until no other Hermes process downloads. The system drops the lock when a process dies."""
    with path.open("a+b") as lock:
        while not _try_lock(lock):
            time.sleep(1)
        yield


def _try_lock(lock) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _download(asset: Asset, target: Path, progress: Progress) -> None:
    digest, done = hashlib.sha256(), 0
    with urllib.request.urlopen(asset.url, timeout=60) as response, target.open("wb") as out:
        while chunk := response.read(CHUNK):
            done += len(chunk)
            if done > asset.size:
                break
            out.write(chunk)
            digest.update(chunk)
            progress(asset.name, done, asset.size)
    if done != asset.size or digest.hexdigest() != asset.sha256:
        raise InstallError(f"{asset.name} is incomplete or changed; it was not installed. Try again.")
