
import argparse
import threading
import time

from kokoro_mlx import KokoroTTS


PASSAGE = """
Speech recognition systems convert spoken language into text.
Voice activity detection helps identify when someone starts and
stops speaking.

A speech synthesis model performs the opposite task. It converts
written text into an audio waveform that can be played through
speakers or headphones.

For our document reader, these systems must work together.
The application should read an article aloud, allow someone
to pause and ask a question, and then continue reading from
the correct position.

Our goal is to keep this processing local, responsive, and
reliable on Apple Silicon hardware.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["regular", "stream"],
        default="stream",
    )
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    stop_event = threading.Event()

    try:
        with KokoroTTS.from_pretrained() as tts:
            # Warm up the model before benchmarking.
            tts.generate(
                "Hello, world.",
                voice=args.voice,
            )

            print(f"Mode: {args.mode}")
            print(f"Voice: {args.voice}")
            print("Starting playback...", flush=True)

            start = time.perf_counter()

            tts.speak(
                PASSAGE,
                voice=args.voice,
                speed=args.speed,
                stream=(args.mode == "stream"),
                stop_event=stop_event,
                sample_rate=24000,
            )

            elapsed = time.perf_counter() - start
            print(f"Total elapsed: {elapsed:.3f}s")

    except KeyboardInterrupt:
        stop_event.set()
        print("\nPlayback interrupted.")


if __name__ == "__main__":
    main()
