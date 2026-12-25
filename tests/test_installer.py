import threading
import unittest
from unittest import mock

from support import load

installer_module = load("installer")
assets = load("assets")


class InstallerTest(unittest.TestCase):
    def setUp(self):
        self.engine = mock.Mock(device="Fake GPU")
        self.engine.store.missing.return_value = [mock.Mock(size=60), mock.Mock(size=40)]
        self.installer = installer_module.Installer(self.engine)
        self.addCleanup(self.installer.close)

    def finish(self):
        self.installer._thread.join(10)
        self.assertFalse(self.installer.running)

    def test_downloads_once_reports_progress_and_warms_up(self):
        reached, go_on = threading.Event(), threading.Event()

        def install(model, progress):
            progress("engine", 60, 60)
            progress("model", 10, 40)
            reached.set()
            go_on.wait(10)

        self.engine.store.install.side_effect = install
        self.installer.start("turbo")
        self.assertTrue(reached.wait(10))
        self.installer.start("turbo")
        self.assertTrue(self.installer.running)
        self.assertEqual(self.installer.percent, 70)
        self.engine.transcribe.assert_not_called()
        go_on.set()
        self.finish()
        self.engine.store.install.assert_called_once()
        self.engine.transcribe.assert_called_once_with(mock.ANY, "turbo", warm_up=True)
        self.assertEqual(self.installer.error, "")

    def test_waits_before_trying_again_after_a_failure(self):
        for problem in (assets.InstallError("offline"), RuntimeError("offline")):
            with self.subTest(type(problem).__name__), self.assertLogs(installer_module.logger, "WARNING"):
                self.engine.store.install.reset_mock()
                self.engine.store.install.side_effect = problem
                self.installer._retry_at = 0
                self.installer.start("turbo")
                self.finish()
                self.assertEqual(self.installer.error, "offline")
                self.installer.start("turbo")
                self.engine.store.install.assert_called_once()

    def test_stops_when_hermes_closes(self):
        def install(model, progress):
            self.installer.close()
            progress("engine", 1, 60)

        self.engine.store.install.side_effect = install
        with self.assertLogs(installer_module.logger, "WARNING"):
            self.installer.start("turbo")
            self.finish()
        self.assertIn("closing", self.installer.error)
        self.engine.transcribe.assert_not_called()
        self.installer._retry_at = 0
        self.installer.start("turbo")
        self.engine.store.install.assert_called_once()


if __name__ == "__main__":
    unittest.main()
