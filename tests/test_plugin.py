import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from support import ROOT, load

try:
    from hermes_sdk.testing import FakeServices, TestHost
except ImportError:
    raise unittest.SkipTest("hermes_sdk is not available")

package = load()
audio = load("audio")
assets = load("assets")


class Ui:
    interactive = True

    def __init__(self, answer):
        self.confirm = lambda prompt, default=False: answer


class ProviderTest(unittest.TestCase):
    def setUp(self):
        self.engine = mock.Mock()
        self.engine.transcribe.return_value = "halo"
        self.services = mock.Mock()
        self.services.settings.get.side_effect = lambda key, default=None: self.settings.get(key, default)
        self.services.media.transcribe_local.return_value = mock.Mock(text="hello", provider="local")
        self.settings = {}
        self.provider = package.GpuDictation(self.engine, self.services)
        self.provider._installer = self.installer = mock.Mock(running=False, error="", percent=43)
        patch = mock.patch.object(package, "decode", return_value=b"pcm")
        self.decode = patch.start()
        self.addCleanup(patch.stop)

    def test_success(self):
        result = self.provider.transcribe("a.webm", model=None, language="id-ID", prompt="KP")
        self.assertEqual(result, {"success": True, "transcript": "halo", "provider": "gpu-dictation"})
        self.engine.transcribe.assert_called_once_with(b"pcm", "turbo", "id", "KP")
        self.installer.start.assert_not_called()

    def test_language_tags(self):
        for tag, code in {None: None, "": None, "auto": None, "pt_BR": "pt", "EN": "en"}.items():
            self.assertEqual(package._language(tag), code)

    def test_first_dictation_starts_the_download_and_uses_hermes_meanwhile(self):
        self.engine.store.has_engine = False
        result = self.provider.transcribe("a.webm")
        self.assertEqual(result, {"success": True, "transcript": "hello", "provider": "local"})
        self.installer.start.assert_called_once_with("turbo")
        self.engine.transcribe.assert_not_called()

    def test_uses_hermes_until_the_warm_up_is_done(self):
        self.installer.running = True
        self.assertEqual(self.provider.transcribe("a.webm")["provider"], "local")
        self.engine.transcribe.assert_not_called()

    def test_says_what_is_going_on_without_a_local_recognizer(self):
        self.engine.store.has_engine = False
        self.services.media.transcribe_local.side_effect = RuntimeError("none installed")
        self.assertIn("43%", self.provider.transcribe("a.webm")["error"])
        self.installer.error = "offline"
        self.assertIn("offline", self.provider.transcribe("a.webm")["error"])

    def test_shows_live_words_only_when_ready_and_on_a_gpu(self):
        config = self.services.backends.config
        config.return_value = {}
        self.engine.device_type = ""
        self.assertTrue(self.provider.streaming_capable)
        for problem in ("cpu in use", "cpu chosen", "installing", "no engine", "no model", "unknown model"):
            with self.subTest(problem):
                self.engine.device_type = "cpu" if problem == "cpu in use" else "gpu"
                self.settings = {"device": "cpu"} if problem == "cpu chosen" else {}
                self.installer.running = problem == "installing"
                self.engine.store.has_engine = problem != "no engine"
                self.engine.store.has_model.return_value = problem != "no model"
                config.return_value = {"model": "huge"} if problem == "unknown model" else {}
                self.assertFalse(self.provider.streaming_capable)

    def test_live_session_uses_the_chosen_model_language_and_terms(self):
        self.services.backends.config.return_value = {"model": "small"}
        self.engine.request.return_value = {"parts": [{"text": "halo", "end": 1}], "language": "id"}
        session = self.provider.open_stream_session(language="id-ID", prompt="KP")
        session.push_audio(bytes(8))
        self.assertEqual(session.finalize()["transcript"], "halo")
        self.engine.request.assert_called_once_with(bytes(16), "small", "id", "KP", live=False)

    def test_automatic_download_can_be_switched_off(self):
        self.settings["auto_download"] = False
        self.engine.store.has_model.return_value = False
        self.assertIn("setup --model small", self.provider.transcribe("a.webm", model="small")["error"])
        self.installer.start.assert_not_called()

    def test_never_raises(self):
        self.decode.side_effect = ValueError("broken file")
        for message, options in {"Unknown model": dict(model="huge"), "broken file": {}}.items():
            with self.subTest(message), mock.patch.object(package.logger, "exception"):
                result = self.provider.transcribe("a.webm", **options)
                self.assertFalse(result["success"])
                self.assertIn(message, result["error"])


class Backends:
    """Records what the plugin selects."""

    def __init__(self, problem=None):
        self.provider, self.block, self.problem = "local", {}, problem

    def selected(self, family):
        return self.provider

    def update_config(self, name, change, *, family, select):
        if self.problem:
            raise self.problem
        change(self.block)
        self.provider = name


class HostTest(unittest.TestCase):
    answer = False

    def host(self, problem=None, **settings):
        self.backends = Backends(problem)
        services = FakeServices(settings=settings, backends=self.backends)
        host = TestHost(package.plugin, services=services, ui=Ui(self.answer))
        self.addCleanup(host.dispose)
        return host

    def test_registers_one_provider(self):
        host = self.host()
        (factory,) = package.plugin.speech_factories
        provider = factory(host.services.to_services())
        self.addCleanup(package._providers.remove, provider)
        self.assertEqual(provider.name, "gpu-dictation")
        self.assertTrue(provider.is_available())
        with mock.patch.object(package, "native_wheel", return_value=None):
            self.assertFalse(provider.is_available())
        self.assertIn("first dictation", provider.get_setup_schema()["tag"])
        self.assertEqual(provider.default_model(), "turbo")

    def test_settings(self):
        for settings, expected in (
            ({}, ("auto", 900)),
            ({"device": " Radeon ", "unload_after_idle_seconds": 0}, ("radeon", 0)),
            ({"unload_after_idle_seconds": "soon"}, ("auto", 900)),
        ):
            engine = package._new_engine(self.host(**settings).services.to_services())
            self.assertEqual(engine._options(), expected)

    def test_setup_asks_downloads_tests_and_selects(self):
        with mock.patch.object(assets.Store, "install") as download, mock.patch.object(package.Engine, "transcribe"):
            self.assertIn("Nothing was downloaded", str(self.host().run_command("gpu-dictation setup")))
            download.assert_not_called()
            self.assertEqual(self.backends.provider, "local")
            self.answer = True
            self.assertIn("now uses it", str(self.host().run_command("gpu-dictation setup")))
            self.answer = False
            self.host().run_command("gpu-dictation setup", ["--yes", "--model", "small"])
            self.assertEqual((self.backends.provider, self.backends.block), ("gpu-dictation", {"model": "small"}))
            self.assertEqual(download.call_count, 2)

    def test_setup_says_how_to_select_it_when_hermes_refuses(self):
        with mock.patch.object(assets.Store, "install"), mock.patch.object(package.Engine, "transcribe"):
            result = str(self.host(PermissionError("managed")).run_command("gpu-dictation setup", ["--yes"]))
        self.assertIn("managed", result)
        self.assertIn("hermes config set stt.provider gpu-dictation", result)

    def test_status_and_remove(self):
        self.assertIn("Not downloaded", str(self.host().run_command("gpu-dictation status")))
        self.assertIn("Nothing to remove", str(self.host().run_command("gpu-dictation remove")))
        host = self.host()
        self.backends.provider = "gpu-dictation"
        self.assertIn("Switch first", str(host.run_command("gpu-dictation remove")))

    def test_packaged_files_exist(self):
        for name in ("after-install.md", "skills/setup/SKILL.md"):
            self.assertTrue((ROOT / name).is_file())


class DecodeTest(unittest.TestCase):
    def setUp(self):
        try:
            import av  # noqa: F401
        except ImportError:
            self.skipTest("av is not available")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "clip.wav"

    def test_resamples_stereo_to_16_khz_mono(self):
        samples = [int(12000 * math.sin(i / 20)) for i in range(44100)]
        with wave.open(str(self.path), "wb") as clip:
            clip.setnchannels(2)
            clip.setsampwidth(2)
            clip.setframerate(44100)
            clip.writeframes(b"".join(struct.pack("<hh", s, s) for s in samples))
        decoded = memoryview(audio.decode(str(self.path))).cast("f")
        self.assertAlmostEqual(len(decoded), 16000, delta=50)
        self.assertAlmostEqual(max(decoded), 12000 / 32768, delta=0.02)

    def test_a_file_without_audio_fails(self):
        self.path.write_bytes(b"not audio")
        with self.assertRaises(Exception):
            audio.decode(str(self.path))


if __name__ == "__main__":
    unittest.main()
