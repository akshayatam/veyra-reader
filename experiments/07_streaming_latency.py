
import time

from kokoro_mlx import KokoroTTS

from importlib.machinery import SourceFileLoader

module = SourceFileLoader(
    "streaming_experiment",
    "experiments/06_streaming_tts.py",
).load_module()

PASSAGE = module.PASSAGE


def main():
    with KokoroTTS.from_pretrained() as tts:
        tts.generate("Hello, world.")

        started = time.perf_counter()
        chunks = 0
        samples = 0

        for chunk in tts.generate_stream(
            PASSAGE,
            voice="af_heart",
            sample_rate=24000,
        ):
            chunks += 1
            samples += len(chunk)

            elapsed = time.perf_counter() - started

            if chunks == 1:
                print(f"First chunk: {elapsed:.3f}s")

            print(
                f"Chunk {chunks}: "
                f"{len(chunk) / 24000:.2f}s audio"
            )

        total = time.perf_counter() - started

        print(f"\nTotal generation time: {total:.3f}s")
        print(f"Total audio duration: {samples / 24000:.3f}s")
        print(f"Number of chunks: {chunks}")


if __name__ == "__main__":
    main()
