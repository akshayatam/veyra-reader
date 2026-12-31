import argparse
import sys
from pathlib import Path

from veyra_reader.reader.document import load_document


def inspect_document(path: str) -> None:
    document = load_document(path)

    print(f"Title: {document.title}")
    print(f"Document ID: {document.document_id}")
    print(f"Version: {document.version}")
    print(f"Readable segments: {len(document.segments)}")


def read_document(args: argparse.Namespace) -> None:
    # Delayed import keeps metadata inspection lightweight.
    from veyra_reader.audio.kokoro import KokoroEngine
    from veyra_reader.reader.narrator import Narrator
    from veyra_reader.reader.state import ReadingStateStore

    document = load_document(args.document)

    state_path = Path.home() / ".local/share/veyra-reader/reading_state.json"

    state = ReadingStateStore(state_path)

    with KokoroEngine() as speech:
        narrator = Narrator(speech, state)
        narrator.read(
            document,
            voice=args.voice,
            speed=args.speed,
            reset=args.reset,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="veyra-reader",
        description="Local-first voice-interactive document reader.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect document metadata",
    )
    inspect_parser.add_argument("document")

    read_parser = subparsers.add_parser(
        "read",
        help="Narrate a document",
    )
    read_parser.add_argument("document")
    read_parser.add_argument(
        "--voice",
        default="af_heart",
    )
    read_parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
    )
    read_parser.add_argument(
        "--reset",
        action="store_true",
    )

    # Preserve the old CLI syntax:
    # veyra-reader samples/example.md
    argv = sys.argv[1:]

    if (
        argv
        and argv[0] not in {"inspect", "read", "-h", "--help"}
        and not argv[0].startswith("-")
    ):
        argv = ["inspect", *argv]

    args = parser.parse_args(argv)

    if args.command == "inspect":
        inspect_document(args.document)

    elif args.command == "read":
        if args.speed <= 0:
            parser.error("--speed must be positive")

        read_document(args)


if __name__ == "__main__":
    main()
