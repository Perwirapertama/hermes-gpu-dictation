import importlib.util
import unittest
from types import SimpleNamespace as Fake

from support import ROOT

spec = importlib.util.spec_from_file_location("gpu_dictation_worker", ROOT / "worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

RADEON = Fake(description="AMD Radeon 780M Graphics", device_type="igpu")
RTX = Fake(description="NVIDIA GeForce RTX 5060 Laptop GPU", device_type="gpu")
CPU = Fake(description="AMD Ryzen 7 260 w/ Radeon 780M Graphics ", device_type="cpu")


class PickTest(unittest.TestCase):
    def test_pick(self):
        devices = [RADEON, RTX, CPU]
        self.assertIsNone(worker.pick(devices, "auto"))
        self.assertIs(worker.pick(devices, "cpu"), CPU)
        self.assertIs(worker.pick(devices, "igpu"), RADEON)
        self.assertIs(worker.pick(devices, "radeon"), RADEON)
        self.assertIs(worker.pick(devices, "rtx 5060"), RTX)
        with self.assertRaisesRegex(LookupError, "Found: AMD Radeon.*NVIDIA"):
            worker.pick(devices, "arc")


class PiecesTest(unittest.TestCase):
    def split(self, *seconds, longest=worker.WINDOW):
        found = [Fake(start_sample=a * 16000, end_sample=b * 16000) for a, b in seconds]
        parts = worker.pieces(Fake(run=lambda audio, **options: Fake(segments=found)), range(100 * 16000), longest)
        return [(start // 16000, end // 16000) for start, end in parts]

    def test_keeps_pauses_between_words_but_not_the_ends(self):
        self.assertEqual(self.split((2, 4), (6, 8)), [(2, 8)])

    def test_splits_long_speech_at_pauses(self):
        self.assertEqual(self.split((1, 10), (11, 29), (30, 40), (45, 60)), [(1, 29), (30, 40), (45, 60)])
        self.assertEqual(self.split((0, 14), (15, 28), (29, 40), (41, 57)), [(0, 28), (29, 57)])

    def test_keeps_long_speech_whole_when_allowed(self):
        self.assertEqual(self.split((1, 40), (41, 90), longest=100 * 16000), [(1, 90)])

    def test_speech_without_a_pause_stays_whole(self):
        self.assertEqual(self.split((0, 50), (51, 60)), [(0, 50), (51, 60)])

    def test_silence_gives_nothing(self):
        self.assertEqual(self.split(), [])


class MarksTest(unittest.TestCase):
    def test_notices_long_speech_without_marks(self):
        words = "satu dua tiga empat lima enam"
        self.assertTrue(worker.lacks_marks(words, 10 * 16000))
        self.assertFalse(worker.lacks_marks(words, 7 * 16000))
        self.assertFalse(worker.lacks_marks("satu dua tiga, empat lima enam.", 12 * 16000))
        self.assertTrue(worker.lacks_marks(f"Satu, dua, tiga. {words * 5}", 30 * 16000))
        self.assertFalse(worker.lacks_marks("", 30 * 16000))

    def test_adds_marks_and_capitals(self):
        for text, again, expected in (
            ("aku makan dulu nanti lanjut", "Aku makan dulu, nanti lanjut.", "aku makan dulu, nanti lanjut."),
            ("sudah aman besok lanjut", "Sudah aman? Besok lanjut.", "sudah aman? Besok lanjut."),
            ("di ruang rapat Dimana ego", "Di ruang rapat, di mana ego", "di ruang rapat, dimana ego"),
            ("penulis Morgan Housel", "Penulis, Morgan Housel", "penulis, Morgan Housel"),
            ("versi 3 5 di pt buma", "Versi 3.5 di PT. Buma", "versi 3 5 di pt. Buma"),
            ("satu, dua tiga", "Satu. Dua, tiga", "satu, dua, tiga"),
            ("今天很好我们走吧", "今天很好，我们走吧。", "今天很好，我们走吧。"),
            ("كيف حالك أنا بخير", "كيف حالك؟ أنا بخير.", "كيف حالك؟ أنا بخير."),
            ("", "Halo.", ""),
        ):
            with self.subTest(text):
                self.assertEqual(worker.add_marks(text, again), expected)

    def test_never_takes_words_from_the_example(self):
        text = "aku sudah selesai menulis laporan lalu istirahat sebentar di rumah"
        again = "Kabarku baik. Aku sudah selesai menulis laporan, lalu istirahat sebentar di rumah."
        expected = "aku sudah selesai menulis laporan, lalu istirahat sebentar di rumah."
        self.assertEqual(worker.add_marks(text, again), expected)
        self.assertEqual(worker.add_marks(text, "Kamu sudah makan, atau belum?"), text)


if __name__ == "__main__":
    unittest.main()
