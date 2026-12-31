from collections.abc import Callable

from veyra_reader.audio.base import SpeechEngine
from veyra_reader.reader.document import Document
from veyra_reader.reader.state import ReadingStateStore


class Narrator:
    """Coordinates document narration and persistent progress."""

    def __init__(
        self,
        speech: SpeechEngine,
        state: ReadingStateStore,
        command_provider: Callable[[str], str] = input,
    ) -> None:
        self.speech = speech
        self.state = state
        self.command_provider = command_provider

    def _pause_command(self) -> str:
        while True:
            try:
                command = (
                    self.command_provider("[r]esume, [n]ext, [p]revious, [q]uit: ")
                    .strip()
                    .lower()
                )
            except (KeyboardInterrupt, EOFError):
                return "q"

            if command in {"r", "n", "p", "q"}:
                return command

            print("Unknown command.")

    def read(
        self,
        document: Document,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        reset: bool = False,
    ) -> None:
        if speed <= 0:
            raise ValueError("Speech speed must be positive")

        total = len(document.segments)

        if reset:
            self.state.save(document, 0)

        index = self.state.load(document)

        print(f"\nDocument: {document.title}")
        print(f"Segments: {total}")
        print(f"Voice: {voice}")

        if index == total:
            print("Document already completed. Use --reset to read it again.")
            return

        print(f"Starting at segment {index + 1}.")
        print("Press Ctrl+C during playback to pause.")

        while index < total:
            segment = document.segments[index]

            # Save the current segment before attempting playback.
            self.state.save(document, index)

            print(
                f"\n[{index + 1}/{total}] {segment.text}",
                flush=True,
            )

            try:
                self.speech.speak(
                    segment.text,
                    voice=voice,
                    speed=speed,
                )

            except KeyboardInterrupt:
                self.speech.stop()
                print(
                    f"\n[PAUSED] Segment {index + 1}",
                    flush=True,
                )

                command = self._pause_command()

                if command == "q":
                    self.state.save(document, index)
                    print("Reading position saved.")
                    return

                if command == "n":
                    index += 1

                elif command == "p":
                    index = max(0, index - 1)

                # "r" leaves index unchanged.
                self.state.save(document, index)
                continue

            # Only advance after successful playback.
            index += 1
            self.state.save(document, index)

        print("\nDocument completed.")
