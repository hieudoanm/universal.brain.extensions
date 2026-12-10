"""Tests for OpenBCISource — board mapping only, no hardware."""

import pytest

from universal_brain_openbci.source import BOARDS, OpenBCISource


def test_known_boards_map_to_brainflow_ids():
    assert BOARDS["cyton"] == 0
    assert BOARDS["ganglion"] == 1
    assert BOARDS["cyton_daisy"] == 2
    assert BOARDS["ganglion_wifi"] == 4
    assert BOARDS["cyton_wifi"] == 5
    assert "ganglion_native" in BOARDS


def test_unknown_board_raises():
    with pytest.raises(ValueError, match="unknown OpenBCI board"):
        OpenBCISource("not-a-board")


def test_board_name_recorded():
    src = OpenBCISource("ganglion")
    assert src.board_name == "ganglion"
    assert src.board_id == BOARDS["ganglion"]
