"""
qmatrix.circuits
================

Qiskit circuit construction for Q-Matrix states (Section 8).

Provides helpers to build entangled quantum circuits encoding
semantic concept networks, and to extract density matrices
via statevector simulation.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from .core import DensityMatrix, QMatrix

try:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector, DensityMatrix as QiskitDM, partial_trace
    HAS_QISKIT = True
except ImportError:
    HAS_QISKIT = False


def _require_qiskit():
    if not HAS_QISKIT:
        raise ImportError(
            "Qiskit is required for circuit construction. "
            "Install with: pip install qiskit"
        )


def semantic_circuit(concepts: List[str],
                     thetas: Dict[str, float],
                     correlations: Dict[Tuple[str, str], float],
                     n_qubits_per_concept: int = 1) -> "QuantumCircuit":
    """Build an entangled Q-Matrix circuit for a semantic concept network.

    Parameters
    ----------
    concepts : list of str
        Semantic labels.
    thetas : dict
        Mapping concept → polar angle θ for initial Ry rotation.
        Membership ≈ sin²(θ/2).
    correlations : dict
        Mapping (concept_a, concept_b) → correlation strength ∈ [0, 1].
        Implemented as controlled-Rz gates.
    n_qubits_per_concept : int
        Number of qubits per concept (default 1).

    Returns
    -------
    QuantumCircuit
        The constructed circuit.
    """
    _require_qiskit()

    n = len(concepts)
    q = n_qubits_per_concept
    total_qubits = n * q
    qc = QuantumCircuit(total_qubits)

    # Encode individual concept states
    for i, concept in enumerate(concepts):
        theta = thetas.get(concept, np.pi / 2)
        qubit_start = i * q
        qc.ry(theta, qubit_start)

        # Internal entanglement for multi-qubit concepts
        for j in range(1, q):
            qc.cx(qubit_start, qubit_start + j)

    # Inter-concept correlations
    for (c1, c2), strength in correlations.items():
        if c1 in concepts and c2 in concepts:
            i1 = concepts.index(c1)
            i2 = concepts.index(c2)
            qc.crz(2 * np.pi * strength, i1 * q, i2 * q)

    return qc


def simulate_qmatrix(qc: "QuantumCircuit",
                     concepts: List[str],
                     n_qubits_per_concept: int = 1) -> QMatrix:
    """Simulate a circuit and return the Q-Matrix.

    Parameters
    ----------
    qc : QuantumCircuit
        The Q-Matrix circuit.
    concepts : list of str
        Semantic labels (one per subsystem).
    n_qubits_per_concept : int
        Qubits per concept.

    Returns
    -------
    QMatrix
        The global Q-Matrix with labeled subsystems.
    """
    _require_qiskit()

    sv = Statevector.from_instruction(qc)
    rho_global = np.outer(sv.data, sv.data.conj())
    dm = DensityMatrix(rho_global)

    q = n_qubits_per_concept
    subsystem_dims = [2**q] * len(concepts)

    return QMatrix(dm, subsystem_dims, concepts)


def extract_sections_qiskit(qc: "QuantumCircuit",
                             concepts: List[str],
                             n_qubits_per_concept: int = 1
                             ) -> Dict[str, DensityMatrix]:
    """Extract individual concept density matrices via Qiskit partial_trace.

    This provides an alternative to QMatrix.section() using
    Qiskit's built-in partial trace for validation.
    """
    _require_qiskit()

    n = len(concepts)
    q = n_qubits_per_concept
    sv = Statevector.from_instruction(qc)
    full_dm = QiskitDM(sv)

    sections = {}
    for i, concept in enumerate(concepts):
        # Qubits belonging to this concept
        keep_qubits = list(range(i * q, (i + 1) * q))
        # Qubits to trace out
        trace_qubits = [j for j in range(n * q) if j not in keep_qubits]
        reduced = partial_trace(full_dm, trace_qubits)
        sections[concept] = DensityMatrix(reduced.data)

    return sections
