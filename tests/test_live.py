import time
import unittest
from array import array
from unittest import mock

from support import load

try:
    live = load("live")
except ImportError:
    raise unittest.SkipTest("hermes_sdk is not available")
EngineError = load("engine").EngineError

SECOND = b"\0\0" * 16000


def reply(*parts, language="id"):
    return {"parts": [{"text": text, "end": int(end * 16000)} for text, end in parts], "language": language}


class LiveSessionTest(unittest.TestCase):
    def setUp(self):
        self.recognize = mock.Mock()
        self.session = live.LiveSession(self.recognize, None, "gpu-dictation")
        patch = mock.patch.object(live, "INTERVAL", 0)
        patch.start()
        self.addCleanup(patch.stop)

    def push(self, seconds, answer):
        """Push audio and wait for the update it starts."""
        self.recognize.side_effect = [answer]
        self.session.push_audio(SECOND * seconds)
        self.session._thread.join(10)

    def heard(self, call=-1):
        audio, language, is_live = self.recognize.call_args_list[call].args
        return len(audio) / live.SECOND, language, is_live

    def test_converts_the_audio(self):
        self.recognize.return_value = reply()
        self.session.push_audio(array("h", [0, 16384, -32768]).tobytes() * 4000 + b"x")
        self.session._thread.join(10)
        audio = memoryview(self.recognize.call_args.args[0]).cast("f")
        self.assertEqual((len(audio), list(audio[:3])), (12000, [0.0, 0.5, -1.0]))

    def test_keeps_finished_parts_and_repeats_only_the_end(self):
        self.push(20, reply(("one", 19)))
        self.assertEqual(self.session.partial_transcript(), "one")
        self.push(20, reply(("one two", 25), ("three", 39)))
        self.assertEqual(self.heard(), (40, None, True))
        self.assertEqual(self.session.partial_transcript(), "one two three")
        self.push(5, reply(("three four", 19)))
        self.assertEqual(self.heard(), (20, "id", True))
        self.assertEqual(self.session.partial_transcript(), "one two three four")

    def test_forgets_silence(self):
        self.push(30, reply())
        self.push(5, reply(("hello", 5)))
        self.assertEqual(self.heard()[0], 6)
        self.assertEqual(self.session.partial_transcript(), "hello")

    def test_final_text_comes_from_the_whole_recording(self):
        self.push(40, reply(("one", 25), ("two", 39)))
        self.session._run_seconds = 0.3
        self.recognize.side_effect = [reply(("One, two.", 39))]
        result = self.session.finalize()
        self.assertEqual(result, {"success": True, "transcript": "One, two.", "provider": "gpu-dictation"})
        self.assertEqual(self.heard(), (40, None, False))

    def test_slow_devices_finish_only_the_end(self):
        self.push(40, reply(("one", 25), ("two", 39)))
        self.session._run_seconds = 2
        self.recognize.side_effect = [reply(("two three", 14))]
        self.assertEqual(self.session.finalize()["transcript"], "one two three")
        self.assertEqual(self.heard(), (15, "id", False))

    def test_a_failure_stops_the_updates_and_leaves_the_rest_to_hermes(self):
        for problem in (EngineError("no engine"), RuntimeError("no engine")):
            with self.subTest(type(problem).__name__), mock.patch.object(live.logger, "exception"):
                self.setUp()
                self.push(1, problem)
                self.session.push_audio(SECOND)
                self.assertEqual(self.recognize.call_count, 1)
                result = self.session.finalize()
                self.assertEqual((result["success"], result["error"]), (False, "no engine"))

    def test_joins_chinese_without_spaces(self):
        self.push(40, reply(("你好", 25), ("世界", 39), language="zh"))
        self.assertEqual(self.session.partial_transcript(), "你好世界")

    def test_never_runs_twice_at_once(self):
        self.recognize.side_effect = lambda *arguments: time.sleep(0.2) or reply(("a", 1))
        for _ in range(5):
            self.session.push_audio(SECOND)
        self.assertEqual(self.recognize.call_count, 1)
        self.session._thread.join(10)

    def test_no_audio(self):
        self.assertEqual(self.session.finalize(), {"success": True, "transcript": "", "provider": "gpu-dictation"})
        self.recognize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
