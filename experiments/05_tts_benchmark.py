
import argparse
import time

import sounddevice as sd
from kokoro_mlx import KokoroTTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    text = (
        "Hello, I am experimenting with my first local "
        "speech to speech application. I want to know "
        "if it can understand my voice and repeat what I say."
    )

    with KokoroTTS.from_pretrained() as tts:
        print("Warming up...")
        tts.generate("Hello, world.", voice=args.voice)

        start = time.perf_counter()
        result = tts.generate(
            text,
            voice=args.voice,
            speed=args.speed,
        )
        generation_time = time.perf_counter() - start

        duration = result.duration
        rtf = generation_time / duration

        print(f"Voice: {args.voice}")
        print(f"Generation time: {generation_time:.3f}s")
        print(f"Audio duration: {duration:.3f}s")
        print(f"Real-time factor: {rtf:.3f}")
        print(f"Generation speed: {1 / rtf:.2f}x real time")

        print("Playing audio...")
        playback_start = time.perf_counter()

        # Kokoro MLX defaults to 48 kHz output.
        sd.play(result.audio, samplerate=result.sample_rate)
        sd.wait()

        playback_time = time.perf_counter() - playback_start
        print(f"Playback time: {playback_time:.3f}s")
        print(f"Sample rate: {result.sample_rate} Hz")
        print(f"Number of samples: {len(result.audio)}")


if __name__ == "__main__":
    main()
