
import argparse
from pathlib import Path

from kokoro_mlx import KokoroTTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="Hello from SpeechLab.")
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--list-voices", action="store_true")
    args = parser.parse_args()

    if args.speed <= 0:
        parser.error("--speed must be positive")

    with KokoroTTS.from_pretrained() as tts:
        if args.list_voices:
            print("\n".join(tts.list_voices()))
            return

        output = Path("outputs") / f"{args.voice}.wav"
        output.parent.mkdir(exist_ok=True)

        result = tts.save(
            args.text,
            str(output),
            voice=args.voice,
            speed=args.speed,
        )

        print(f"Voice: {result.voice}")
        print(f"Duration: {result.duration:.2f}s")
        print(f"Output: {output}")

        tts.speak(
            args.text,
            voice=args.voice,
            speed=args.speed,
        )


if __name__ == "__main__":
    main()
