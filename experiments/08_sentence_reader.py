
import time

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


def main():
    with KokoroTTS.from_pretrained() as tts:
        tts.generate("Warm up.", voice="af_heart")

        for index, sentence in enumerate(SENTENCES, start=1):
            print(
                f"\n[{index}/{len(SENTENCES)}] {sentence}",
                flush=True,
            )

            started = time.perf_counter()
            result = tts.generate(
                sentence,
                voice="af_heart",
            )

            elapsed = time.perf_counter() - started

            print(f"Generation: {elapsed:.3f}s")
            print(f"Audio duration: {result.duration:.3f}s")

            try:
                sd.play(
                    result.audio,
                    samplerate=result.sample_rate,
                )
                sd.wait()
            except KeyboardInterrupt:
                sd.stop()
                print(
                    f"\nInterrupted during sentence {index}."
                )
                return

        print("\nDocument reading completed.")


if __name__ == "__main__":
    main()
