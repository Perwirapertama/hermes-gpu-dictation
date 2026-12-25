"""Speaks the worker protocol without an engine. The model file's text says how to misbehave."""

import json
import sys
import time
from pathlib import Path

_, engine_dir, command, *rest = sys.argv


def reply(**message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


if command == "devices":
    reply(devices=[{"device": "Fake GPU", "type": "gpu"}])
    sys.exit()

model, vad, device = rest
behavior = Path(model).read_text()
with open(Path(engine_dir) / "starts.txt", "a") as log:
    log.write(device + "\n")
if behavior == "unknown device":
    reply(error="No device matches")
    sys.exit()
if behavior == "never loads" or (behavior == "no GPU memory" and device != "cpu"):
    sys.exit(3)
reply(device="Fake CPU" if device == "cpu" else "Fake GPU", type="cpu" if device == "cpu" else "gpu")
while line := sys.stdin.buffer.readline():
    request = json.loads(line)
    received = len(sys.stdin.buffer.read(request["bytes"]))
    if device != "cpu" and behavior == "crashes":
        sys.exit(1)
    if behavior == "bad recording":
        reply(error="cannot be transcribed")
        continue
    if device != "cpu" and behavior == "hangs":
        time.sleep(60)
    text = f"{device} {received} {request['language']} {request['prompt']}"
    reply(parts=[{"text": text, "end": received // 4}], language=request["language"])
