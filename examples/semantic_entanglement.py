#!/usr/bin/env python3
"""
Semantic Entanglement: Bell state Q-Matrix (Section 7.3 of the paper).

Demonstrates:
- Q-Matrix construction from a global entangled state
- Extraction of local sections via partial trace
- Quantum mutual information revealing correlations
- The gap between global and local entropy as entanglement signature
"""

import numpy as np
from qmatrix import DensityMatrix, QMatrix


def main():
    # --- Bell state: two maximally entangled concepts ---
    print("=== Q-Matrix: Bell State (Two Entangled Concepts) ===\n")

    psi_bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    qm_bell = QMatrix.from_pure_state(psi_bell, [2, 2], ["A", "B"])
    print(qm_bell)

    print("\n--- Local Sections (partial traces) ---\n")
    for label in qm_bell.labels:
        rho = qm_bell.section(label)
        print(f"ρ_{label} =")
        print(f"  {rho.matrix[0,0].real:.4f}  {rho.matrix[0,1]:.4f}")
        print(f"  {rho.matrix[1,0]:.4f}  {rho.matrix[1,1].real:.4f}")
        print(f"  Purity: {rho.purity:.4f}")
        print(f"  Entropy: {rho.von_neumann_entropy:.4f} bits\n")

    mi = qm_bell.mutual_information("A", "B")
    print(f"Quantum mutual information I(A:B) = {mi:.4f} bits")
    print("  (Maximum for two qubits = 2 bits)")

    print("\n--- Entanglement Signature ---\n")
    rho_global = qm_bell.rho_global
    global_entropy = rho_global.von_neumann_entropy
    local_sum = sum(qm_bell.section(l).von_neumann_entropy for l in qm_bell.labels)
    print(f"  Global entropy:         {global_entropy:.4f} bits (pure → 0)")
    print(f"  Sum of local entropies: {local_sum:.4f} bits")
    print(f"  Excess (correlation):   {local_sum - global_entropy:.4f} bits")
    print("\n  Each section is maximally mixed (no local information),")
    print("  yet the global state is pure. All information is in correlations.")

    # --- A three-concept Q-Matrix ---
    print("\n\n=== Q-Matrix: Three Entangled Concepts ===\n")

    psi_abc = np.zeros(8, dtype=complex)
    psi_abc[0b000] = 1.0
    psi_abc[0b110] = 1.0
    psi_abc[0b101] = 1.0
    psi_abc /= np.linalg.norm(psi_abc)

    qm_abc = QMatrix.from_pure_state(psi_abc, [2, 2, 2], ["A", "B", "C"])
    print(qm_abc)

    print("\n--- Pairwise Mutual Information ---\n")
    pairs = [("A", "B"), ("A", "C"), ("B", "C")]
    for a, b in pairs:
        mi_val = qm_abc.mutual_information(a, b)
        print(f"  I({a}:{b}) = {mi_val:.4f}")

    print("\n  All three pairs are significantly correlated.")
    print("  Tripartite entanglement constrains local sections")
    print("  beyond what independent models can reproduce.")

    local_sum_abc = sum(qm_abc.section(l).von_neumann_entropy for l in qm_abc.labels)
    global_entropy_abc = qm_abc.rho_global.von_neumann_entropy
    print(f"\n  Total correlation: {local_sum_abc - global_entropy_abc:.4f} bits")


if __name__ == "__main__":
    main()
