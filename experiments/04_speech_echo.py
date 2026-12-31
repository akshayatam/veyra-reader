import argparse
import subprocess
import tempfile
import time
import wave
from collections import deque
from pathlib import Path
from queue import Empty, Full, Queue

import numpy as np
import sounddevice as sd
import torch
from kokoro_mlx import KokoroTTS
from silero_vad import load_silero_vad

SAMPLE_RATE = 16000
CHUNK_SIZE = 512
SPEECH_THRESHOLD = 0.5
END_SILENCE = 0.8
MIN_SPEECH = 0.4
MAX_UTTERANCE = 15.0

WHISPER_DIR = Path.home() / "development/whisper.cpp"
WHISPER_BIN = WHISPER_DIR / "build/bin/whisper-cli"
WHISPER_MODEL = WHISPER_DIR / "models/ggml-base.en.bin"


def capture_utterance(vad):
    """Capture exactly one speech segment."""

    vad.reset_states()

    audio_queue = Queue(maxsize=128)
    preroll = deque(maxlen=10)

    recording = []
    active = False
    speech_samples = 0
    silence_samples = 0

    def callback(indata, frames, time_info, status):
        try:
            audio_queue.put_nowait(indata[:, 0].copy())
        except Full:
            pass

    # The microphone is open only inside this block.
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=CHUNK_SIZE,
        dtype="float32",
        callback=callback,
    ):
        print("\n[LISTENING] Speak now.", flush=True)

        while True:
            try:
                chunk = audio_queue.get(timeout=0.5)
            except Empty:
                continue

            probability = vad(
                torch.from_numpy(chunk),
                SAMPLE_RATE,
            ).item()

            is_speech = probability >= SPEECH_THRESHOLD

            if not active:
                preroll.append(chunk)

                if is_speech:
                    active = True
                    recording = list(preroll)
                    speech_samples = CHUNK_SIZE
                    silence_samples = 0

                    print("[RECORDING]", flush=True)

                continue

            recording.append(chunk)

            if is_speech:
                speech_samples += CHUNK_SIZE
                silence_samples = 0
            else:
                silence_samples += CHUNK_SIZE

            duration = sum(len(part) for part in recording) / SAMPLE_RATE

            finished = (
                silence_samples / SAMPLE_RATE >= END_SILENCE
                or duration >= MAX_UTTERANCE
            )

            if not finished:
                continue

            audio = np.concatenate(recording)

            if speech_samples / SAMPLE_RATE < MIN_SPEECH:
                active = False
                recording = []
                preroll.clear()
                speech_samples = 0
                silence_samples = 0
                vad.reset_states()
                continue

            return audio


def save_wav(path, audio):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())


def transcribe(audio):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "speech.wav"
        save_wav(path, audio)

        result = subprocess.run(
            [
                str(WHISPER_BIN),
                "-m",
                str(WHISPER_MODEL),
                "-f",
                str(path),
                "-l",
                "en",
                "-t",
                "8",
                "-np",
                "-nt",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        return " ".join(result.stdout.split()).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    if args.speed <= 0:
        parser.error("--speed must be positive")

    if not WHISPER_BIN.is_file():
        parser.error("Whisper CLI binary not found")

    if not WHISPER_MODEL.is_file():
        parser.error("Whisper model not found")

    torch.set_num_threads(1)
    vad = load_silero_vad()

    print("SpeechLab — Speech Echo")
    print(f"Voice: {args.voice}")
    print("Press Ctrl+C to stop.")

    try:
        # Load Kokoro once for the entire session.
        with KokoroTTS.from_pretrained() as tts:
            while True:
                audio = capture_utterance(vad)

                print("[TRANSCRIBING]", flush=True)
                stt_start = time.perf_counter()

                try:
                    text = transcribe(audio)
                except subprocess.CalledProcessError as exc:
                    print(f"Whisper error: {exc.stderr}")
                    continue

                stt_time = time.perf_counter() - stt_start

                if not text:
                    print("[EMPTY TRANSCRIPT]")
                    continue

                print(f"\nYou said: {text}")
                print(f"STT time: {stt_time:.2f}s")

                print("[SPEAKING]", flush=True)
                tts_start = time.perf_counter()

                try:
                    tts.speak(
                        text,
                        voice=args.voice,
                        speed=args.speed,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"TTS error: {exc}")
                    continue

                tts_time = time.perf_counter() - tts_start
                print(f"\nTTS playback time: {tts_time:.2f}s")

                # capture_utterance() reopens the mic
                # only after playback finishes.

    except KeyboardInterrupt:
        print("\nSpeechLab stopped.")


if __name__ == "__main__":
    main()
