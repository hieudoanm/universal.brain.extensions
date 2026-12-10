"""List supported OpenBCI boards."""

import sys

from .source import BOARDS


def main() -> int:
    for name, board_id in sorted(BOARDS.items()):
        print(f"{name:20s} board_id={board_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
