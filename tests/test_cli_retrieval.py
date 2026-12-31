import sys
from unittest.mock import patch

import pytest

from veyra_reader import cli


def test_ask_accepts_dense_retrieval():
    argv = [
        "veyra-reader",
        "ask",
        "sample.md",
        "What does this explain?",
        "--retrieval",
        "dense",
    ]

    with (
        patch.object(sys, "argv", argv),
        patch.object(cli, "ask_document") as mocked,
    ):
        cli.main()

    args = mocked.call_args.args[0]

    assert args.command == "ask"
    assert args.retrieval == "dense"
    assert args.question == "What does this explain?"


def test_chat_accepts_auto_retrieval():
    argv = [
        "veyra-reader",
        "chat",
        "sample.md",
        "--retrieval",
        "auto",
    ]

    with (
        patch.object(sys, "argv", argv),
        patch.object(cli, "chat_document") as mocked,
    ):
        cli.main()

    args = mocked.call_args.args[0]

    assert args.command == "chat"
    assert args.retrieval == "auto"


def test_default_retrieval_is_bm25():
    argv = [
        "veyra-reader",
        "chat",
        "sample.md",
    ]

    with (
        patch.object(sys, "argv", argv),
        patch.object(cli, "chat_document") as mocked,
    ):
        cli.main()

    assert mocked.call_args.args[0].retrieval == "bm25"


def test_invalid_retrieval_mode_rejected():
    argv = [
        "veyra-reader",
        "chat",
        "sample.md",
        "--retrieval",
        "hybrid",
    ]

    with patch.object(sys, "argv", argv):
        with pytest.raises(SystemExit) as exc:
            cli.main()

    assert exc.value.code == 2


def test_legacy_inspect_syntax():
    argv = [
        "veyra-reader",
        "sample.md",
    ]

    with (
        patch.object(sys, "argv", argv),
        patch.object(cli, "inspect_document") as mocked,
    ):
        cli.main()

    mocked.assert_called_once_with("sample.md")
