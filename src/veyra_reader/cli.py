import argparse

from veyra_reader.reader.document import load_document


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="veyra-reader",
        description="Local-first voice-interactive document reader.",
    )

    parser.add_argument(
        "document",
        nargs="?",
        help="Path to a Markdown or TXT document",
    )

    args = parser.parse_args()

    if args.document is None:
        parser.print_help()
        return

    document = load_document(args.document)

    print(f"Title: {document.title}")
    print(f"Document ID: {document.document_id}")
    print(f"Version: {document.version}")
    print(f"Readable segments: {len(document.segments)}")


if __name__ == "__main__":
    main()
