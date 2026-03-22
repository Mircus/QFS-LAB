"""
qmatrix — Quantum Fuzzy Sets and the Q-Matrix Framework
========================================================

A Python reference implementation accompanying the paper
"Quantum Fuzzy Sets Revisited: Density Matrices, Decoherence,
and the Q-Matrix Framework" (Mannucci, 2025).

Status: alpha / reference implementation.

Modules
-------
core          Density matrices, Quantum Fuzzy Sets, Q-Matrix
categorical   Category QFS: morphisms, tensor, dagger, classicality tests
information   Fidelity, Holevo information, coherence measures
circuits      Qiskit circuit construction (optional dependency)
"""

from .core import DensityMatrix, QuantumFuzzySet, QMatrix
from .categorical import (
    QuantumChannel,
    QFSMorphism,
    identity_morphism,
    tensor_product_qfs,
    tensor_product_morphism,
    is_classical,
    admits_frobenius_algebra,  # backward-compatible alias for is_classical
    classical_membership_values,
)
from .information import (
    fidelity,
    bures_distance,
    trace_distance,
    holevo_information,
    similarity_matrix,
)

__version__ = "0.1.0"
__author__ = "M. A. Mannucci"

__all__ = [
    "DensityMatrix",
    "QuantumFuzzySet",
    "QMatrix",
    "QuantumChannel",
    "QFSMorphism",
    "identity_morphism",
    "tensor_product_qfs",
    "tensor_product_morphism",
    "is_classical",
    "admits_frobenius_algebra",
    "classical_membership_values",
    "fidelity",
    "bures_distance",
    "trace_distance",
    "holevo_information",
    "similarity_matrix",
]
