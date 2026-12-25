"""The speech engine, in its own process so that a GPU driver crash cannot take Hermes down.

    worker.py ENGINE_DIR devices
    worker.py ENGINE_DIR serve MODEL VAD DEVICE

`serve` answers one JSON line per request. A request is a JSON line followed by `bytes` bytes of
16 kHz mono float32 audio. The process ends when its standard input closes.
"""

import json
import os
import re
import sys
from difflib import SequenceMatcher

PADDING_MS = 400
# Whisper guesses at less; while the user speaks there is more to come.
SHORTEST = 24000
MARKS = ".,?!،؟"
WIDE_MARKS = "。、，？！"
# Whisper often leaves out punctuation in these languages, unless the text before has some. Examples for
# other languages did not help in tests.
EXAMPLES = {
    "ar": "مرحبا، كيف حالك؟ أنا بخير. اليوم أريد أن أتحدث قليلا، ثم أعود إلى العمل. هل أكلت، أم ليس بعد؟",
    "id": "Halo, apa kabar? Kabarku baik. Hari ini aku mau cerita sedikit, lalu lanjut bekerja. "
    "Kamu sudah makan, atau belum?",
    "ja": "こんにちは、お元気ですか？はい、元気です。今日は少し話をして、それから仕事に戻ります。もうご飯を食べましたか？",
    "zh": "你好，你今天好不好？我很好。今天我想聊一聊，然后继续工作。你吃饭了吗？",
}
# Whisper reads 30 seconds at a time and uses the list of terms only for the first of these windows.
WINDOW = 28 * 16000
# In longer recordings Whisper drifts: it drops punctuation and gets more words wrong.
LONGEST_IN_ONE_GO = 120 * 16000


def pick(devices, wanted):
    """None lets the engine choose, which prefers a dedicated GPU over an integrated one."""
    if wanted == "auto":
        return None
    for device in devices:
        if wanted == device.device_type or wanted in device.description.lower():
            return device
    names = ", ".join(d.description.strip() for d in devices)
    raise LookupError(f"No device matches {wanted!r}. Found: {names}")


def lacks_marks(text, samples):
    """Whether someone spoke for about eight seconds without any punctuation mark."""
    stretches = [sum(map(str.isalnum, stretch)) for stretch in re.split(f"[{MARKS}{WIDE_MARKS}]", text)]
    return max(stretches) * samples > sum(stretches) * 8 * 16000


def add_marks(text, again):
    """`text` with the punctuation of `again`, another transcript of the same speech. No word changes."""
    here, there = ([i for i, char in enumerate(words) if char.isalnum()] for words in (text, again))
    matcher = SequenceMatcher(None, [text[i].lower() for i in here], [again[i].lower() for i in there], autojunk=False)
    if matcher.ratio() < 0.8:
        return text
    marks, small = {}, set()
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            if again[there[b + k]].islower():
                small.add(here[a + k])
            if mark := re.match(rf"[^\w\s]*?(?:([{MARKS}])(?=\s|$)|([{WIDE_MARKS}]))", again[there[b + k] + 1 :]):
                marks[here[a + k]] = mark[1] or mark[2]
    done, added = text[: here[0]] if here else text, ""
    for i, end in zip(here, [*here[1:], len(text)]):
        gap = text[i + 1 : end]
        mark = marks.get(i, "")
        fits = not re.search(rf"[{MARKS}{WIDE_MARKS}]|\s\S", gap) and (mark in WIDE_MARKS or gap or end == len(text))
        if added and added in ".?!":
            done += text[i].upper()
        elif added and i in small:
            # Whisper had begun a sentence here without ending the one before.
            done += text[i].lower()
        else:
            done += text[i]
        added = mark if fits else ""
        if added:
            gap = gap.rstrip() + mark + (" " if mark in MARKS and end < len(text) else "")
        done += gap
    return done


def pieces(vad, audio, longest, longest_speech_ms=None):
    """Cut silence off both ends, for which Whisper invents words, and split at pauses where a piece
    would be longer than `longest` samples. Returns (start, end) pairs, none when nobody speaks."""
    found = []
    for spoken in vad.run(audio, speech_pad_ms=PADDING_MS, max_speech_ms=longest_speech_ms).segments:
        if found and spoken.end_sample - found[-1][0] <= longest:
            found[-1][1] = spoken.end_sample
        else:
            found.append([spoken.start_sample, spoken.end_sample])
    return found


def describe(device):
    return {"device": device.description.strip(), "type": device.device_type}


def serve(engine, reply, model_path, vad_path, wanted):
    try:
        device = pick(engine.backends(), wanted.lower())
    except LookupError as exc:
        reply(error=str(exc))
        return
    model = engine.Model(model_path, device=device)
    session = model.session()
    vad = engine.Model(vad_path).vad_session()
    languages = set(model.capabilities.languages)
    reply(**describe(model.device))

    def answer(request, audio):
        language = request["language"] if request["language"] in languages else None
        options = engine.WhisperRunOptions(initial_prompt=request["prompt"]) if request["prompt"] else None
        if not audio:
            found = []
        elif request["warm_up"]:
            found = [(0, len(audio))]
        elif request["live"]:
            # Speech without any pause is cut as well, so that every update stays quick.
            found = pieces(vad, audio, WINDOW, WINDOW // 16)
        else:
            # A prompt only reaches the first window of a run.
            split = options or len(audio) > LONGEST_IN_ONE_GO
            found = pieces(vad, audio, WINDOW if split else len(audio))
        parts = []
        for start, end in found:
            if request["live"] and end - start < SHORTEST:
                parts.append({"text": "", "end": end})
                continue
            result = session.run(audio[start:end], language=language, family=options)
            language = language or result.language or None
            text = result.text.strip()
            unfinished = request["live"] and end == found[-1][1]
            if language in EXAMPLES and not options and not unfinished and lacks_marks(text, end - start):
                example = engine.WhisperRunOptions(initial_prompt=EXAMPLES[language])
                again = [
                    session.run(audio[start + a : start + b], language=language, family=example).text.strip()
                    for a, b in pieces(vad, audio[start:end], WINDOW)
                ]
                # Whisper sometimes writes the example instead of what was said, so only the marks are used.
                text = add_marks(text, " ".join(again))
            parts.append({"text": text, "end": end})
        return {"parts": parts, "language": language}

    while line := sys.stdin.buffer.readline():
        request = json.loads(line)
        audio = memoryview(sys.stdin.buffer.read(request["bytes"])).cast("f")
        try:
            reply(**answer(request, audio))
        except engine.InvalidArgument as exc:
            # The recording is at fault. Any other error ends this process, and the CPU gets a try.
            reply(error=f"The recording cannot be transcribed: {exc}")


def main():
    # Native code may print; keep the reply channel to ourselves.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    def reply(**message):
        out.write(json.dumps(message).encode() + b"\n")
        out.flush()

    engine_dir, command, *rest = sys.argv[1:]
    sys.path.insert(0, engine_dir)
    import transcribe_cpp

    if command == "devices":
        reply(devices=[describe(d) for d in transcribe_cpp.backends()])
    else:
        serve(transcribe_cpp, reply, *rest)


if __name__ == "__main__":
    main()
