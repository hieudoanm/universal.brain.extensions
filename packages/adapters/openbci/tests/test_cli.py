"""Tests for the ubci-list CLI."""

from universal_brain_openbci.cli import main
from universal_brain_openbci.source import BOARDS


def test_main_lists_all_boards(capsys):
    assert main() == 0
    out = capsys.readouterr().out
    for name in BOARDS:
        assert name in out
