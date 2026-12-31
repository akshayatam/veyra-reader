import argparse
import sys
from pathlib import Path

from veyra_reader.reader.document import load_document
from veyra_reader.reader.strategy import create_retriever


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


def show_context(args: argparse.Namespace) -> None:
    from veyra_reader.reader.context import (
        build_reading_context,
    )
    from veyra_reader.reader.state import ReadingStateStore

    document = load_document(args.document)

    state_path = Path.home() / ".local/share/veyra-reader/reading_state.json"

    store = ReadingStateStore(state_path)
    index = store.load(document)

    if index == len(document.segments):
        print("Document completed. Use --at to inspect a specific segment.")

        if args.at is None:
            return

    if args.at is not None:
        index = args.at - 1

    context = build_reading_context(
        document,
        index,
        before=args.before,
        after=args.after,
    )

    print(context.to_prompt())


def ask_document(args: argparse.Namespace) -> None:
    from veyra_reader.llm.ollama import OllamaModel
    from veyra_reader.llm.qa import DocumentQA
    from veyra_reader.reader.context import (
        build_reading_context,
    )
    from veyra_reader.reader.retrieval import (
        retrieve_reading_context,
    )
    from veyra_reader.reader.state import ReadingStateStore

    document = load_document(args.document)

    state_path = Path.home() / ".local/share/veyra-reader/reading_state.json"

    store = ReadingStateStore(state_path)

    index = args.at - 1 if args.at is not None else store.load(document)

    if index == len(document.segments):
        print("Document completed. Pass --at to select a segment.")
        return

    if not 0 <= index < len(document.segments):
        raise ValueError("Reading position is out of range")

    if args.retrieval == "bm25":
        # Preserve the original ask command's local
        # context window and --before/--after behavior.
        context = build_reading_context(
            document,
            index,
            before=args.before,
            after=args.after,
        )
    else:
        # Dense and auto modes retrieve relevant evidence
        # while preserving the current reading segment.
        retriever = create_retriever(
            document,
            mode=args.retrieval,
        )

        context = retrieve_reading_context(
            document,
            index,
            args.question,
            retriever=retriever,
        )

    qa = DocumentQA(OllamaModel(model=args.model))

    response = qa.ask(
        question=args.question,
        context=context,
    )

    print(f"\nQuestion: {args.question}")
    print(f"\nVeyra: {response.answer}")

    if response.citations:
        print("\nSources: " + ", ".join(response.citations))

    if not response.supported:
        print("\n[Insufficient document evidence]")


def chat_document(args: argparse.Namespace) -> None:
    from veyra_reader.llm.conversation import (
        DocumentConversation,
    )
    from veyra_reader.llm.ollama import OllamaModel
    from veyra_reader.llm.qa import DocumentQA
    from veyra_reader.reader.state import ReadingStateStore

    document = load_document(args.document)

    state_path = Path.home() / ".local/share/veyra-reader/reading_state.json"

    store = ReadingStateStore(state_path)

    index = args.at - 1 if args.at is not None else store.load(document)

    # If narration has completed, start the conversation
    # from the final readable segment.
    if index == len(document.segments):
        index = len(document.segments) - 1

    if not 0 <= index < len(document.segments):
        raise ValueError("Reading position is out of range")

    # Construct retrieval once per chat session.
    # Cached document embeddings are reused.
    retriever = create_retriever(
        document,
        mode=args.retrieval,
    )

    conversation = DocumentConversation(
        document=document,
        qa=DocumentQA(OllamaModel(model=args.model)),
        current_index=index,
        retriever=retriever,
    )

    print(f"\nVeyra — {document.title}")
    print(f"Reading position: {index + 1}")
    print(f"Retrieval: {args.retrieval}")
    print("Ask questions about the document.")
    print("Type /quit to exit.\n")

    while True:
        try:
            question = input("You: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nConversation ended.")
            break

        if question.lower() in {
            "/quit",
            "/exit",
        }:
            break

        if not question:
            continue

        try:
            result = conversation.ask(question)

        except (RuntimeError, ValueError) as exc:
            print(f"Error: {exc}")
            continue

        print(f"\nVeyra: {result.answer}")

        if result.citations:
            print("Sources: " + ", ".join(result.citations))

        if not result.supported:
            print("[Insufficient document evidence]")

        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="veyra-reader",
        description=("Local-first voice-interactive document reader."),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # --------------------------------------------------
    # inspect
    # --------------------------------------------------

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect document metadata",
    )

    inspect_parser.add_argument("document")

    # --------------------------------------------------
    # read
    # --------------------------------------------------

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

    # --------------------------------------------------
    # context
    # --------------------------------------------------

    context_parser = subparsers.add_parser(
        "context",
        help="Inspect context around the reading position",
    )

    context_parser.add_argument("document")

    context_parser.add_argument(
        "--at",
        type=int,
        default=None,
        help="One-based segment number",
    )

    context_parser.add_argument(
        "--before",
        type=int,
        default=2,
    )

    context_parser.add_argument(
        "--after",
        type=int,
        default=2,
    )

    # --------------------------------------------------
    # ask
    # --------------------------------------------------

    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a local LLM about the current document",
    )

    ask_parser.add_argument("document")
    ask_parser.add_argument("question")

    ask_parser.add_argument(
        "--model",
        default="qwen3:4b",
    )

    ask_parser.add_argument(
        "--at",
        type=int,
        default=None,
        help="One-based reading position",
    )

    ask_parser.add_argument(
        "--before",
        type=int,
        default=3,
    )

    ask_parser.add_argument(
        "--after",
        type=int,
        default=3,
    )

    ask_parser.add_argument(
        "--retrieval",
        choices=("bm25", "dense", "auto"),
        default="bm25",
        help=("Retrieval strategy (default: bm25)"),
    )

    # --------------------------------------------------
    # chat
    # --------------------------------------------------

    chat_parser = subparsers.add_parser(
        "chat",
        help="Start a document-grounded conversation",
    )

    chat_parser.add_argument("document")

    chat_parser.add_argument(
        "--model",
        default="qwen3:4b",
    )

    chat_parser.add_argument(
        "--at",
        type=int,
        default=None,
        help="One-based reading position",
    )

    chat_parser.add_argument(
        "--retrieval",
        choices=("bm25", "dense", "auto"),
        default="bm25",
        help=("Retrieval strategy (default: bm25)"),
    )

    # --------------------------------------------------
    # Backward compatibility
    # --------------------------------------------------

    # Preserve the old syntax:
    # veyra-reader samples/example.md
    argv = sys.argv[1:]

    commands = {
        "inspect",
        "read",
        "context",
        "ask",
        "chat",
        "-h",
        "--help",
    }

    if argv and argv[0] not in commands and not argv[0].startswith("-"):
        argv = ["inspect", *argv]

    args = parser.parse_args(argv)

    # --------------------------------------------------
    # Dispatch
    # --------------------------------------------------

    if args.command == "inspect":
        inspect_document(args.document)

    elif args.command == "read":
        if args.speed <= 0:
            parser.error("--speed must be positive")

        read_document(args)

    elif args.command == "context":
        if args.before < 0 or args.after < 0:
            parser.error("--before and --after must be non-negative")

        if args.at is not None and args.at < 1:
            parser.error("--at must be at least 1")

        show_context(args)

    elif args.command == "ask":
        if args.before < 0 or args.after < 0:
            parser.error("--before and --after must be non-negative")

        if args.at is not None and args.at < 1:
            parser.error("--at must be at least 1")

        try:
            ask_document(args)

        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "chat":
        if args.at is not None and args.at < 1:
            parser.error("--at must be at least 1")

        try:
            chat_document(args)

        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
