import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from support import load

engine_module = load("engine")
Store = load("assets").Store


class EngineTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Store(Path(folder.name) / "data with space é")
        self.store.engine.mkdir(parents=True)
        self.store.vad.parent.mkdir()
        self.device, self.idle = "auto", 0
        self.engine = engine_module.Engine(self.store, lambda: (self.device, self.idle))
        self.addCleanup(self.engine.close)
        patch = mock.patch.object(engine_module, "WORKER", Path(__file__).with_name("fake_worker.py"))
        patch.start()
        self.addCleanup(patch.stop)
        self.behave("")

    def behave(self, how, model="turbo"):
        self.store.model(model).write_text(how)

    @property
    def starts(self):
        return (self.store.engine / "starts.txt").read_text().split()

    def test_sends_audio_and_options_and_reuses_the_worker(self):
        self.assertEqual(self.engine.transcribe(b"1234" * 5000, "turbo", "id", "Hermes\n"), "auto 20000 id Hermes\n")
        self.assertEqual(self.engine.transcribe(b"", "turbo"), "auto 0 None None")
        self.assertEqual(self.starts, ["auto"])
        self.assertEqual(self.engine.device, "Fake GPU")

    def test_restarts_for_another_model_or_device(self):
        self.behave("", "small")
        self.engine.transcribe(b"", "turbo")
        self.engine.transcribe(b"", "small")
        self.device = "radeon"
        self.engine.transcribe(b"", "small")
        self.assertEqual(self.starts, ["auto", "auto", "radeon"])

    def test_uses_the_cpu_when_the_gpu_fails(self):
        for how in ("crashes", "no GPU memory"):
            with self.subTest(how):
                self.engine.close()
                self.behave(how)
                with self.assertLogs(engine_module.logger, "WARNING"):
                    self.assertEqual(self.engine.transcribe(b"1234", "turbo"), "cpu 4 None None")
                # No second attempt on the GPU while this worker lives.
                self.assertEqual(self.engine.transcribe(b"", "turbo"), "cpu 0 None None")
                self.assertEqual(self.starts[-2:], ["auto", "cpu"])

    def test_a_bad_recording_does_not_cost_the_gpu(self):
        self.behave("bad recording")
        for _ in range(2):
            with self.assertRaisesRegex(engine_module.EngineError, "cannot be transcribed"):
                self.engine.transcribe(b"1234", "turbo")
        self.assertEqual(self.starts, ["auto"])

    def test_uses_the_cpu_when_the_gpu_hangs(self):
        self.behave("hangs")
        with mock.patch.object(engine_module, "RUN_TIMEOUT", 1), self.assertLogs(engine_module.logger, "WARNING"):
            self.assertEqual(self.engine.transcribe(b"", "turbo"), "cpu 0 None None")

    def test_reports_an_engine_that_never_loads(self):
        self.behave("never loads")
        with self.assertLogs(engine_module.logger, "WARNING"), self.assertRaisesRegex(engine_module.EngineError, "engine.log"):
            self.engine.transcribe(b"", "turbo")
        self.device = "cpu"
        with self.assertRaises(engine_module.EngineError):
            self.engine.transcribe(b"", "turbo")

    def test_a_wrong_device_name_is_an_error_not_a_fallback(self):
        self.behave("unknown device")
        with self.assertRaisesRegex(engine_module.EngineError, "No device matches"):
            self.engine.transcribe(b"", "turbo")
        self.assertEqual(self.starts, ["auto"])

    def test_recovers_after_the_worker_is_killed_from_outside(self):
        self.engine.transcribe(b"", "turbo")
        self.engine._worker._process.kill()
        self.engine._worker._process.wait()
        self.assertEqual(self.engine.transcribe(b"", "turbo"), "auto 0 None None")

    def test_unloads_when_idle_and_loads_again(self):
        self.idle = 0.3
        self.engine.transcribe(b"", "turbo")
        process = self.engine._worker._process
        process.wait(10)
        self.engine.transcribe(b"", "turbo")
        self.assertEqual(self.starts, ["auto", "auto"])

    def test_parallel_calls_do_not_mix(self):
        results = {}

        def call(size):
            results[size] = self.engine.transcribe(b"x" * size, "turbo")

        threads = [threading.Thread(target=call, args=(size,)) for size in range(4, 44, 4)]
        [t.start() for t in threads]
        [t.join(30) for t in threads]
        self.assertEqual(results, {size: f"auto {size} None None" for size in range(4, 44, 4)})
        self.assertEqual(self.starts, ["auto"])

    def test_worker_gets_no_secrets(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "x"}), mock.patch.object(engine_module.subprocess, "Popen") as popen:
            engine_module.Worker([], self.store.root / "log")
        environment = popen.call_args.kwargs["env"]
        self.assertNotIn("OPENAI_API_KEY", environment)
        self.assertIn("PATH", environment)

    def test_lists_devices(self):
        self.assertEqual(self.engine.devices(), [{"device": "Fake GPU", "type": "gpu"}])


if __name__ == "__main__":
    unittest.main()
