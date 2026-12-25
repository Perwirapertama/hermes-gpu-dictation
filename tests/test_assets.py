import hashlib
import io
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from support import load

assets = load("assets")


def asset(name, data):
    return assets.Asset(f"https://example.invalid/{name}", hashlib.sha256(data).hexdigest(), len(data))


def wheel(name):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr(f"{name}/__init__.py", name)
    return buffer.getvalue()


class StoreTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = assets.Store(Path(folder.name) / "data")
        self.files = {"a.whl": wheel("a"), "b.whl": wheel("b"), "turbo.gguf": b"T" * 9, "small.gguf": b"S", "vad.gguf": b"V"}
        pinned = {name: asset(name, data) for name, data in self.files.items()}
        models = {"turbo": pinned["turbo.gguf"], "small": pinned["small.gguf"]}
        self.fetched = []

        def urlopen(url, timeout):
            self.fetched.append(url.rsplit("/", 1)[-1])
            return io.BytesIO(self.files[self.fetched[-1]])

        for target, name, value in (
            (assets, "BINDINGS", pinned["a.whl"]),
            (assets, "native_wheel", lambda: pinned["b.whl"]),
            (assets, "MODELS", models),
            (assets, "VAD", pinned["vad.gguf"]),
            (assets.urllib.request, "urlopen", urlopen),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.store = assets.Store(self.store.root)

    def leftovers(self):
        return list(self.store.root.glob("download-*"))

    def test_installs_once_then_only_what_is_missing(self):
        self.store.install("turbo")
        self.assertTrue(self.store.has_engine and self.store.has_model("turbo"))
        self.assertEqual((self.store.engine / "b" / "__init__.py").read_text(), "b")
        self.fetched.clear()
        self.store.install("turbo")
        self.assertEqual(self.fetched, [])
        self.store.install("small")
        self.assertEqual(self.fetched, ["small.gguf"])
        self.assertEqual(self.leftovers(), [])

    def test_two_processes_download_only_once(self):
        first = assets.Store(self.store.root)
        self.store.root.mkdir()
        with assets._only_one(self.store.root / "download.lock"), mock.patch.object(assets.time, "sleep", lambda s: threading.Event().wait(0.01)):
            waiting = threading.Thread(target=self.store.install, args=("turbo",))
            waiting.start()
            waiting.join(0.3)
            self.assertTrue(waiting.is_alive())
            self.assertEqual(self.fetched, [])
            first._install(first.missing("turbo"), lambda *a: None)
        waiting.join(10)
        self.assertFalse(waiting.is_alive())
        self.assertEqual(sorted(self.fetched), ["a.whl", "b.whl", "turbo.gguf", "vad.gguf"])

    def test_clears_what_an_interrupted_download_left(self):
        (self.store.root / "download-old").mkdir(parents=True)
        self.store.install("turbo")
        self.assertEqual(self.leftovers(), [])

    def test_rejects_changed_short_and_long_files(self):
        for name, bad in (("b.whl", b"x" * len(self.files["b.whl"])), ("turbo.gguf", b"T" * 8), ("turbo.gguf", b"T" * 99)):
            with self.subTest(name=name, size=len(bad)):
                good, self.files[name] = self.files[name], bad
                with self.assertRaisesRegex(assets.InstallError, name):
                    self.store.install("turbo")
                self.files[name] = good
                self.assertFalse(self.store.has_model("turbo") or self.store.engine.exists())
                self.assertEqual(self.leftovers(), [])
        self.store.install("turbo")
        self.assertTrue(self.store.has_model("turbo"))

    def test_network_problems_become_a_readable_error(self):
        with mock.patch.object(assets.urllib.request, "urlopen", side_effect=OSError("offline")):
            with self.assertRaisesRegex(assets.InstallError, "offline"):
                self.store.install("turbo")

    def test_checks_free_space_first(self):
        with mock.patch.object(assets.shutil, "disk_usage", return_value=mock.Mock(free=10)):
            with self.assertRaisesRegex(assets.InstallError, "disk space"):
                self.store.install("turbo")
        self.assertEqual(self.fetched, [])

    def test_a_new_engine_replaces_the_old_one(self):
        old = self.store.root / "engine-0.0.1"
        old.mkdir(parents=True)
        self.store.install("turbo")
        self.assertFalse(old.exists())

    def test_unsupported_computer(self):
        with mock.patch.object(assets, "native_wheel", return_value=None):
            with self.assertRaisesRegex(assets.InstallError, "no engine build"):
                self.store.install("turbo")

    def test_remove(self):
        self.store.install("turbo")
        self.store.remove()
        self.assertFalse(self.store.root.exists())


class PinsTest(unittest.TestCase):
    def test_every_download_is_pinned_to_an_official_https_source(self):
        pins = [assets.BINDINGS, assets.VAD, *assets.NATIVE.values(), *assets.MODELS.values()]
        for pin in pins:
            with self.subTest(pin.name):
                self.assertRegex(pin.sha256, r"^[0-9a-f]{64}$")
                self.assertGreater(pin.size, 0)
                self.assertRegex(
                    pin.url,
                    r"^https://(files\.pythonhosted\.org/packages/|huggingface\.co/handy-computer/[\w.-]+/resolve/[0-9a-f]{40}/)",
                )
        self.assertTrue(all(assets.ENGINE_VERSION in pin.name for pin in (assets.BINDINGS, *assets.NATIVE.values())))


if __name__ == "__main__":
    unittest.main()
