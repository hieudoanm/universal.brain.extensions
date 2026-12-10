"""universal_brain_lsl — Lab Streaming Layer acquisition adapter."""

from .coordinator import LslCoordinator
from .source import LslSource

__all__ = ["LslCoordinator", "LslSource"]
__version__ = "0.0.1"
