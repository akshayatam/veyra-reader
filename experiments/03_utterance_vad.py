
from collections import deque
from pathlib import Path
from queue import Empty, Queue
import subprocess
import tempfile
import time
import wave

import numpy as np
import sounddevice as sd
import torch
from silero_vad import load_silero_vad


SAMPLE_RATE = 16000
CHUNK_SIZE = 512
SPEECH_THRESHOLD = 0.5
END_SILENCE_SECONDS = 0.8
MIN_SPEECH_SECONDS = 0.4
MAX_UTTERANCE_SECONDS = 15.0

WHISPER_DIR = Path.home() / "development/whisper.cpp"
BINARY = WHISPER_DIR / "build/bin/whisper-cli"
MODEL = WHISPER_DIR / "models/ggml-base.en.bin"


def save_wav(path: Path, audio: np.ndarray):
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())


def transcribe(audio: np.ndarray) -> str:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "utterance.wav"
        save_wav(path, audio)

        result = subprocess.run(
            [
                str(BINARY),
                "-m", str(MODEL),
                "-f", str(path),
                "-l", "en",
                "-t", "8",
                "-np",
                "-nt",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        return " ".join(result.stdout.split()).strip()


def main():
    if not BINARY.is_file() or not MODEL.is_file():
        raise FileNotFoundError(
            "Check Whisper binary and model paths."
        )

    torch.set_num_threads(1)
    vad = load_silero_vad()
    audio_queue = Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"Audio warning: {status}")
        audio_queue.put(indata[:, 0].copy())

    preroll = deque(maxlen=10)
    recording = []
    active = False
    speech_samples = 0
    silence_samples = 0

    print("SpeechLab — Utterance detection")
    print("Speak, pause, and watch the final transcript.")
    print("Press Ctrl+C to stop.\n")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE,
            callback=callback,
        ):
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
                        print("● Recording...", flush=True)
                    continue

                recording.append(chunk)

                if is_speech:
                    speech_samples += CHUNK_SIZE
                    silence_samples = 0
                else:
                    silence_samples += CHUNK_SIZE

                duration = (
                    sum(len(part) for part in recording)
                    / SAMPLE_RATE
                )

                finished = (
                    silence_samples / SAMPLE_RATE
                    >= END_SILENCE_SECONDS
                )

                if duration >= MAX_UTTERANCE_SECONDS:
                    finished = True

                if not finished:
                    continue

                audio = np.concatenate(recording)
                valid = (
                    speech_samples / SAMPLE_RATE
                    >= MIN_SPEECH_SECONDS
                )

                recording = []
                preroll.clear()
                active = False
                speech_samples = 0
                silence_samples = 0

                if not valid:
                    continue

                print("Transcribing...", flush=True)
                started = time.perf_counter()

                try:
                    text = transcribe(audio)
                    elapsed = time.perf_counter() - started

                    if text:
                        print(f"\nTranscript: {text}")
                        print(f"Inference: {elapsed:.2f}s\n")
                    else:
                        print("No speech recognized.\n")
                except subprocess.CalledProcessError as exc:
                    print(f"Whisper failed: {exc.stderr}")

                # The synchronous transcription pauses audio
                # processing. Discard queued audio for this baseline.
                while not audio_queue.empty():
                    try:
                        audio_queue.get_nowait()
                    except Empty:
                        break

    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
