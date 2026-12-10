"""OpenBCI acquisition source.

Named presets over :class:`universal_brain_brainflow.BrainflowSource` —
OpenBCI boards are supported by BrainFlow, so this package only maps board
names to BrainFlow board ids and sane connection defaults.

    from universal_brain_openbci import OpenBCISource

    # Cyton over USB serial
    src = OpenBCISource("cyton", serial_port="/dev/ttyUSB0")

    # Cyton over WiFi (broadcast or known IP)
    src = OpenBCISource("cyton_wifi", ip_address="192.168.6.2", ip_protocol=2)

    # 8-channel Ganglion
    src = OpenBCISource("ganglion", serial_port="/dev/ttyUSB1")
"""

from __future__ import annotations

from brainflow.board_shim import BoardIds
from universal_brain_brainflow import BrainflowSource

BOARDS: dict[str, int] = {
    "cyton": BoardIds.CYTON_BOARD,
    "cyton_daisy": BoardIds.CYTON_DAISY_BOARD,
    "cyton_daisy_wifi": BoardIds.CYTON_DAISY_WIFI_BOARD,
    "cyton_wifi": BoardIds.CYTON_WIFI_BOARD,
    "ganglion": BoardIds.GANGLION_BOARD,
    "ganglion_native": BoardIds.GANGLION_NATIVE_BOARD,
    "ganglion_wifi": BoardIds.GANGLION_WIFI_BOARD,
}

# Wifi boards need ip_address/ip_protocol kwargs — see BrainFlow docs for
# the board-specific values; this package passes them through unchanged.


class OpenBCISource(BrainflowSource):
    """A BrainflowSource preconfigured for a named OpenBCI board."""

    def __init__(self, board: str = "cyton", **kwargs) -> None:
        try:
            board_id = BOARDS[board]
        except KeyError:
            raise ValueError(
                f"unknown OpenBCI board {board!r}; choose from {sorted(BOARDS)}"
            ) from None
        super().__init__(board_id, **kwargs)
        self.board_name = board
