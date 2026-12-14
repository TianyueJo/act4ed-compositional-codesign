"""CPU-only finite composition tools for the ACT4ED course project.

Empirical component models are assumptions to test, not universal interface
sufficiency or reliability certificates. The package imports no simulator.
"""
from .empirical import (
    Sample, OpenSample, Query, Prediction, ComponentModel, CrossfitResult,
    joint_success_probability, convolve, fit_k1, crossfit_k1,
    fourfold_pairs, crossfit_fourfold_k1, select_candidates, minimal_front,
)

__version__ = "0.1.0"
__all__ = [
    "Sample", "OpenSample", "Query", "Prediction", "ComponentModel", "CrossfitResult",
    "joint_success_probability", "convolve", "fit_k1", "crossfit_k1",
    "fourfold_pairs", "crossfit_fourfold_k1", "select_candidates", "minimal_front",
]
