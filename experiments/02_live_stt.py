
import argparse
import re
import subprocess
from pathlib import Path

import time
from collections import deque
from difflib import SequenceMatcher

WHISPER_DIR = Path.home() / "development/whisper.cpp"

TIMESTAMP_PATTERN = re.compile(
    r"^\[\d{2}:\d{2}:\d{2}\.\d{3}\s*-->\s*"
    r"\d{2}:\d{2}:\d{2}\.\d{3}\]\s*(.*)$"
)



def normalize(text: str) -> str:
    return " ".join(
        text.lower().strip(" .,!?").split()
    )


def is_duplicate(
    text: str,
    recent: deque[tuple[float, str]],
    threshold: float = 0.88,
) -> bool:
    now = time.monotonic()
    normalized = normalize(text)

    # Only compare with recent output.
    while recent and now - recent[0][0] > 10:
        recent.popleft()

    for _, previous in recent:
        similarity = SequenceMatcher(
            None, normalized, previous
        ).ratio()

        if similarity >= threshold:
            return True

    recent.append((now, normalized))
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vad-threshold", type=float, default=0.6)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    binary = WHISPER_DIR / "build/bin/whisper-stream"
    model = WHISPER_DIR / "models/ggml-base.en.bin"

    if not binary.is_file() or not model.is_file():
        parser.error("Whisper binary or model not found")

    command = [
        str(binary),
        "-m", str(model),
        "-t", str(args.threads),
        "--step", "0",
        "--length", "30000",
        "-vth", str(args.vad_threshold),
        "-l", "en",
    ]

    print("SpeechLab — Live STT", flush=True)
    print("Speak into your microphone. Ctrl+C to stop.\n", flush=True)

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        bufsize=1,
    )

    recent_transcripts = deque(maxlen=20)

    try:
        assert process.stdout is not None

        for line in process.stdout:
            match = TIMESTAMP_PATTERN.match(line.strip())

            if match:
                transcript = match.group(1).strip()

                if transcript and not is_duplicate(
                    transcript,
                    recent_transcripts,
                ):
                    print(
                        f"Transcript: {transcript}",
                        flush=True,
                    )

    except KeyboardInterrupt:
        print("\nStopping transcription...", flush=True)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    if process.returncode not in (0, -15, None):
        raise SystemExit(
            f"Whisper exited with code {process.returncode}"
        )


if __name__ == "__main__":
    main()
