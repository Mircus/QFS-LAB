#!/usr/bin/env python3
"""
Cat-Dog-Pet: The running example from the paper (Sections 4 and 9).

Demonstrates Q-Matrix sections, semantic similarity via fidelity,
the classicality test (Proposition 4), and decoherence (Proposition 5).
"""

import numpy as np
from qmatrix import (
    DensityMatrix, QuantumFuzzySet,
    fidelity, similarity_matrix,
    is_classical, classical_membership_values,
)


def main():
    # --- Construct the QFS (Section 4.3) ---
    qfs = QuantumFuzzySet({
        "cat": DensityMatrix([[0.7, 0.3], [0.3, 0.3]]),
        "dog": DensityMatrix([[0.4, 0.2], [0.2, 0.6]]),
        "pet": DensityMatrix([[0.5, 0.1], [0.1, 0.5]]),
    })
    print("=== Quantum Fuzzy Set: Cat-Dog-Pet ===\n")
    print(qfs)

    # --- Membership values ---
    print("\nMembership values (Tr(ρ|1><1|)):")
    for label, val in qfs.membership_values().items():
        print(f"  μ({label}) = {val:.3f}")

    # --- Coherences ---
    print("\nℓ₁ coherence (departure from classicality):")
    for label, coh in qfs.coherences().items():
        print(f"  C({label}) = {coh:.3f}")

    # --- Purity ---
    print("\nPurity Tr(ρ²) (1 = pure, 0.5 = maximally mixed):")
    for label in qfs:
        print(f"  P({label}) = {qfs[label].purity:.3f}")

    # --- Bloch vectors ---
    print("\nBloch vectors:")
    for label in qfs:
        r = qfs[label].bloch_vector
        print(f"  r({label}) = [{r[0]:.3f}, {r[1]:.3f}, {r[2]:.3f}]  "
              f"(|r| = {np.linalg.norm(r):.3f})")

    # --- Semantic similarity via fidelity (Section 7.1) ---
    print("\n=== Semantic Similarity (Uhlmann Fidelity) ===\n")
    F_mat, labels = similarity_matrix(qfs)
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            if j >= i:
                print(f"  F({li}, {lj}) = {F_mat[i,j]:.4f}")

    # --- Check ρ_pet vs ½(ρ_cat + ρ_dog) ---
    print("\n=== Mixture Comparison ===\n")
    mix = 0.5 * (qfs["cat"].matrix + qfs["dog"].matrix)
    diff = np.linalg.norm(qfs["pet"].matrix - mix)
    print(f"  ‖ρ_pet - ½(ρ_cat + ρ_dog)‖ = {diff:.4f}")
    print("  (Nonzero: 'pet' is not the simple equal-weight mixture)")

    # --- Classicality test (Proposition 4) ---
    print("\n=== Classicality Test (Proposition 4) ===\n")
    admits, basis = is_classical(qfs)
    print(f"  Sections pairwise commute: {admits}")
    if not admits:
        print("  → Not classical: sections have non-commuting density matrices")

    # --- Decoherence → classical limit (Proposition 5) ---
    print("\n=== Classical Limit via Decoherence (Proposition 5) ===\n")
    classical_qfs = qfs.decohere()
    print(f"  Is classical after decoherence: {classical_qfs.is_classical()}")
    print("\n  Classical membership values:")
    for label, val in classical_qfs.membership_values().items():
        print(f"    μ_classical({label}) = {val:.3f}")


if __name__ == "__main__":
    main()
