"""PRISM: Projective Root Isolation with Submerged Modes.

Certified computation of all real Z-eigenpairs of symmetric tensors via
real-projective subdivision and dimension-free implicit fiber reduction.
"""

from .atlas import ChartSystem, Poly, certify_general_tensor, replay_verify_general
from .intervals import Interval, enlarge_box, krawczyk_step
from .reduction import (
    certify_reduced_family,
    generate_exact_rational_perturbation,
    make_family_evaluator,
    solve_highdim_instance,
)

__version__ = "0.1.0"
__all__ = [
    "Interval",
    "Poly",
    "ChartSystem",
    "enlarge_box",
    "krawczyk_step",
    "certify_general_tensor",
    "replay_verify_general",
    "make_family_evaluator",
    "certify_reduced_family",
    "generate_exact_rational_perturbation",
    "solve_highdim_instance",
]
