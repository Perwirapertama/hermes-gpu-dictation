"""Install the real engine and transcribe a short clip on the CPU. Needs `av` and a network connection."""

import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

from support import load

CLIP = "https://raw.githubusercontent.com/ggml-org/whisper.cpp/b0a11594aec50892a02cd8d129eee2dfe93a8bb8/samples/jfk.wav"
CLIP_SHA256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"


def main():
    assets, audio, engine = load("assets"), load("audio"), load("engine")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        clip = Path(folder) / "clip.wav"
        clip.write_bytes(urllib.request.urlopen(CLIP, timeout=60).read())
        if hashlib.sha256(clip.read_bytes()).hexdigest() != CLIP_SHA256:
            sys.exit("The test clip changed.")
        store = assets.Store(Path(folder) / "data")
        store.install("base")
        speech = engine.Engine(store, lambda: ("cpu", 0))
        try:
            print("Devices:", speech.devices())
            text = speech.transcribe(audio.decode(str(clip)), "base", "en")
            silence = speech.transcribe(bytes(16000 * 4 * 3), "base", "en")
        except engine.EngineError:
            print(speech.log.read_text(errors="replace"))
            raise
        finally:
            speech.close()
    print("Device:", speech.device)
    print("Text:", text)
    if "what you can do for your country" not in text.lower() or silence:
        sys.exit(f"Unexpected result. Silence gave {silence!r}")


if __name__ == "__main__":
    main()
