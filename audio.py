"""Decode any recording Hermes accepts to 16 kHz mono float32 samples."""

SAMPLE_RATE = 16000


def decode(path: str) -> bytes:
    import av

    samples = bytearray()
    with av.open(path, metadata_errors="ignore") as container:
        # Mixing stereo straight to float adds 3 dB and can clip; through 16-bit it does not.
        mix = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        convert = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)

        def add(frame) -> None:
            for mixed in mix.resample(frame):
                for part in convert.resample(mixed):
                    samples.extend(memoryview(part.planes[0])[: part.samples * 4])

        try:
            for frame in container.decode(audio=0):
                add(frame)
        except av.error.InvalidDataError:
            # A recording that was cut off is still worth transcribing up to that point.
            if not samples:
                raise
        add(None)
    return bytes(samples)
