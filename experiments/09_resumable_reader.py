
import argparse
import json
from pathlib import Path

import sounddevice as sd
from kokoro_mlx import KokoroTTS


SENTENCES = [
    "Speech recognition converts spoken language into text.",
    "Voice activity detection identifies when a person is speaking.",
    "Text to speech models convert written sentences into audio.",
    "Our document reader will combine these technologies.",
    "The reader should pause when someone wants to ask a question.",
    "After answering, it should resume from the correct sentence.",
]

STATE_FILE = Path("outputs/reading_state.json")


def save_position(index: int) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps({"sentence_index": index}, indent=2)
    )


def load_position() -> int:
    if not STATE_FILE.exists():
        return 0

    try:
        data = json.loads(STATE_FILE.read_text())
        index = data["sentence_index"]

        if type(index) is not int:
            return 0

        return max(0, min(index, len(SENTENCES)))

    except (ValueError, KeyError, TypeError, OSError):
        return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    index = 0 if args.reset else load_position()
    if args.reset:
        save_position(0)

    print("SpeechLab — Resumable Reader")
    print("Ctrl+C during playback opens the controls.")

    with KokoroTTS.from_pretrained() as tts:
        try:
            tts.generate("Warm up.", voice=args.voice)

            while index < len(SENTENCES):
                sentence = SENTENCES[index]
                save_position(index)

                print(
                    f"\n[{index + 1}/{len(SENTENCES)}] "
                    f"{sentence}",
                    flush=True,
                )

                result = tts.generate(
                    sentence, voice=args.voice
                )

                try:
                    sd.play(
                        result.audio,
                        samplerate=result.sample_rate,
                    )
                    sd.wait()

                    index += 1
                    save_position(index)
                    continue

                except KeyboardInterrupt:
                    sd.stop()
                    print(
                        f"\n[PAUSED] Sentence {index + 1}"
                    )

                while True:
                    try:
                        command = input(
                            "[r]esume, [n]ext, "
                            "[p]revious, [q]uit: "
                        ).strip().lower()
                    except (KeyboardInterrupt, EOFError):
                        command = "q"

                    if command in ("r", "n", "p", "q"):
                        break

                    print("Unknown command.")

                if command == "q":
                    save_position(index)
                    print("Reading position saved.")
                    return

                if command == "n":
                    index += 1
                elif command == "p":
                    index = max(0, index - 1)

                save_position(index)

            print("\nDocument completed.")
            save_position(0)

        except KeyboardInterrupt:
            sd.stop()
            save_position(index)
            print("\nReader stopped. Position saved.")


if __name__ == "__main__":
    main()
