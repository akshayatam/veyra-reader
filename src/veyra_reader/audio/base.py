from typing import Protocol


class SpeechEngine(Protocol):
    """Interface for synchronous speech generation and playback."""

    def speak(
        self,
        text: str,
        *,
        voice: str,
        speed: float,
    ) -> None:
        """Speak text, returning only after playback completes."""
        ...

    def stop(self) -> None:
        """Stop any active playback."""
        ...
