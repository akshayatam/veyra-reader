import sounddevice as sd
from kokoro_mlx import KokoroTTS


class KokoroEngine:
    """Kokoro MLX synthesis with blocking audio playback."""

    def __init__(self) -> None:
        self._manager = None
        self._tts = None

    def __enter__(self):
        self._manager = KokoroTTS.from_pretrained()
        self._tts = self._manager.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

        if self._manager is not None:
            return self._manager.__exit__(exc_type, exc_value, traceback)

        return False

    def speak(
        self,
        text: str,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
    ) -> None:
        if self._tts is None:
            raise RuntimeError("Kokoro engine is not initialized")

        if speed <= 0:
            raise ValueError("Speech speed must be positive")

        result = self._tts.generate(
            text,
            voice=voice,
            speed=speed,
        )

        sd.play(
            result.audio,
            samplerate=result.sample_rate,
        )
        sd.wait()

    def stop(self) -> None:
        sd.stop()
