"""universal_brain_flow — scientific SDK for neuroscience pipelines.

Stages are thin orchestrators over ``universal_brain_engine`` engine functions; no
algorithm lives here that isn't already tested in the engine.
"""

from .dataset import Dataset
from .pipeline import Pipeline, register_stage

__version__ = "0.1.0"

__all__ = ["Dataset", "Pipeline", "__version__", "register_stage"]
