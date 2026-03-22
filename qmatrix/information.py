"""
qmatrix.information
===================

Quantum information measures reinterpreted as semantic metrics (Section 7).

Implements:
- Uhlmann fidelity (semantic similarity)
- Holevo information (irreducible fuzziness)
- Coherence measures
- Bures distance
"""

import numpy as np
from scipy.linalg import sqrtm
from typing import Dict, List, Tuple
from .core import DensityMatrix, QuantumFuzzySet


def fidelity(rho: DensityMatrix, sigma: DensityMatrix) -> float:
    """Uhlmann fidelity F(ρ, σ) = (Tr √(√ρ σ √ρ))².

    Measures semantic similarity between Q-Matrix sections.
    F = 1 iff ρ = σ; F = 0 iff ρ and σ have orthogonal support.

    Uses eigendecomposition for numerical stability.

    Parameters
    ----------
    rho, sigma : DensityMatrix
        The two states to compare.

    Returns
    -------
    float
        Fidelity in [0, 1].
    """
    if rho.dim != sigma.dim:
        raise ValueError("Density matrices must have the same dimension")
    # Compute √ρ via eigendecomposition for stability
    eigvals_r, eigvecs_r = np.linalg.eigh(rho.matrix)
    eigvals_r = np.maximum(eigvals_r, 0)  # clip tiny negatives
    sqrt_rho = eigvecs_r @ np.diag(np.sqrt(eigvals_r)) @ eigvecs_r.conj().T
    product = sqrt_rho @ sigma.matrix @ sqrt_rho
    # Eigenvalues of the product for stable square root
    eigvals_p = np.linalg.eigvalsh(product)
    eigvals_p = np.maximum(eigvals_p, 0)
    F = np.sum(np.sqrt(eigvals_p)) ** 2
    return float(np.clip(F, 0.0, 1.0))


def bures_distance(rho: DensityMatrix, sigma: DensityMatrix) -> float:
    """Bures distance D_B(ρ, σ) = √(2(1 - √F(ρ, σ))).

    A metric on D(H) derived from fidelity.
    """
    F = fidelity(rho, sigma)
    return float(np.sqrt(2 * (1 - np.sqrt(F))))


def trace_distance(rho: DensityMatrix, sigma: DensityMatrix) -> float:
    """Trace distance D(ρ, σ) = ½ Tr|ρ - σ|."""
    diff = rho.matrix - sigma.matrix
    eigenvalues = np.linalg.eigvalsh(diff)
    return 0.5 * float(np.sum(np.abs(eigenvalues)))


def holevo_information(ensemble: List[Tuple[float, DensityMatrix]]) -> float:
    """Holevo quantity χ = S(Σ p_x ρ_x) - Σ p_x S(ρ_x).

    Bounds the accessible classical information about which state
    was prepared. The gap between χ and the total entropy reveals
    the irreducibly quantum component of fuzziness.

    Parameters
    ----------
    ensemble : list of (probability, DensityMatrix) pairs
        A fuzzy ensemble {p_x, ρ_x} extracted from the Q-Matrix.

    Returns
    -------
    float
        The Holevo information in bits.
    """
    total_prob = sum(p for p, _ in ensemble)
    if abs(total_prob - 1.0) > 1e-8:
        raise ValueError(f"Probabilities must sum to 1, got {total_prob}")

    # Mixture state
    dim = ensemble[0][1].dim
    mixture = np.zeros((dim, dim), dtype=complex)
    for p, rho in ensemble:
        mixture += p * rho.matrix
    rho_mix = DensityMatrix(mixture)

    # χ = S(mixture) - Σ p_x S(ρ_x)
    entropy_mix = rho_mix.von_neumann_entropy
    avg_entropy = sum(p * rho.von_neumann_entropy for p, rho in ensemble)
    return float(entropy_mix - avg_entropy)


def similarity_matrix(qfs: QuantumFuzzySet) -> Tuple[np.ndarray, List[str]]:
    """Compute the pairwise fidelity matrix for a QFS.

    Returns
    -------
    F_matrix : ndarray
        Symmetric matrix with F_ij = F(ρ_i, ρ_j).
    labels : list of str
        Ordered labels corresponding to rows/columns.
    """
    labels = sorted(qfs.index_set)
    n = len(labels)
    F_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            F_val = fidelity(qfs[labels[i]], qfs[labels[j]])
            F_mat[i, j] = F_val
            F_mat[j, i] = F_val
    return F_mat, labels


def coherence_l1(rho: DensityMatrix) -> float:
    """ℓ₁-norm of coherence: C(ρ) = Σ_{i≠j} |ρ_ij|.

    Measures departure from classicality (Section 10.1).
    """
    return rho.coherence_l1


def coherence_relative_entropy(rho: DensityMatrix) -> float:
    """Relative entropy of coherence: C_RE(ρ) = S(Δ(ρ)) - S(ρ).

    Where Δ is the complete dephasing channel (diagonal projection).
    """
    rho_diag = np.diag(np.diag(rho.matrix))
    rho_decohered = DensityMatrix(rho_diag)
    return rho_decohered.von_neumann_entropy - rho.von_neumann_entropy
