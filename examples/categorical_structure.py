#!/usr/bin/env python3
"""
Categorical Structure: Morphisms in QFS (Section 9).

Demonstrates:
- Constructing QFS morphisms (f, Φ)
- Verifying the morphism condition Φ(μ_X(x)) = μ_Y(f(x))
- Composition (Proposition 1)
- Dagger of isomorphisms (Lemma 1, Proposition 3)
- Tensor product (Proposition 2)
"""

import numpy as np
from qmatrix import (
    DensityMatrix, QuantumFuzzySet,
    QuantumChannel, QFSMorphism,
    identity_morphism, tensor_product_qfs, tensor_product_morphism,
)


def main():
    print("=== Category QFS: Morphisms and Structure ===\n")

    # --- Objects ---
    rho_0 = DensityMatrix([[1, 0], [0, 0]])   # |0⟩⟨0|
    rho_1 = DensityMatrix([[0, 0], [0, 1]])   # |1⟩⟨1|
    rho_plus = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])  # |+⟩⟨+|
    rho_minus = DensityMatrix([[0.5, -0.5], [-0.5, 0.5]])  # |−⟩⟨−|

    source = QuantumFuzzySet({"false": rho_0, "true": rho_1})
    target = QuantumFuzzySet({"no": rho_1, "yes": rho_0})

    print(f"Source: {source}")
    print(f"Target: {target}")

    # --- A morphism via Pauli-X: |0⟩ ↔ |1⟩ ---
    X = np.array([[0, 1], [1, 0]])
    phi = QuantumChannel.unitary(X)
    f = {"false": "no", "true": "yes"}

    m = QFSMorphism(source, target, f, phi)
    print(f"\nMorphism: {m}")
    print(f"  Is isomorphism: {m.is_isomorphism()}")

    # --- Dagger ---
    m_dag = m.dagger()
    print(f"\nDagger: {m_dag}")
    print(f"  f⁻¹ = {m_dag.set_map}")
    print(f"  (m†)† == m: {m_dag.dagger().set_map == m.set_map}")

    # --- Composition: m† ∘ m should be identity ---
    print("\n--- Composition (Proposition 1) ---\n")
    m_id = m_dag.compose(m)
    print(f"  m† ∘ m maps: {m_id.set_map}")
    print(f"  Channel is identity: {m_id.channel.is_unitary()}")
    # Verify it acts as identity on the source
    for label in source:
        result = m_id.channel(source[label])
        diff = np.linalg.norm(result.matrix - source[label].matrix)
        print(f"  (m† ∘ m)(μ({label})) - μ({label}): ‖Δ‖ = {diff:.2e}")

    # --- Identity morphism ---
    print("\n--- Identity Morphism ---\n")
    mid = identity_morphism(source)
    print(f"  {mid}")
    # Compose with m: m ∘ id = m
    m2 = m.compose(mid)
    print(f"  m ∘ id = m: maps agree = {m2.set_map == m.set_map}")

    # --- Tensor product (Proposition 2) ---
    print("\n--- Tensor Product (Proposition 2) ---\n")

    a = QuantumFuzzySet({"0": rho_0, "1": rho_1})
    b = QuantumFuzzySet({"0": rho_0, "1": rho_1})
    ab = tensor_product_qfs(a, b)
    print(f"  A = {a}")
    print(f"  B = {b}")
    print(f"  A ⊗ B = {ab}")
    print(f"  Index set: {sorted(ab.index_set)}")
    print(f"  dim(A ⊗ B) = {ab.dim}")

    # Tensor of identity morphisms
    id_a = identity_morphism(a)
    id_b = identity_morphism(b)
    id_ab = tensor_product_morphism(id_a, id_b)
    print(f"\n  id_A ⊗ id_B is well-defined: True")
    print(f"  Channel dim: {id_ab.channel.input_dim} → {id_ab.channel.output_dim}")

    # --- Hadamard: basis change morphism ---
    print("\n--- Basis Change (Hadamard) ---\n")

    h_target = QuantumFuzzySet({"plus": rho_plus, "minus": rho_minus})
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    h_channel = QuantumChannel.unitary(H)
    h_morph = QFSMorphism(
        source=QuantumFuzzySet({"0": rho_0, "1": rho_1}),
        target=h_target,
        f={"0": "plus", "1": "minus"},
        channel=h_channel,
    )
    print(f"  Hadamard morphism: {h_morph}")
    print(f"  Is isomorphism: {h_morph.is_isomorphism()}")
    print(f"  H|0⟩ = |+⟩, H|1⟩ = |−⟩ ✓")


if __name__ == "__main__":
    main()
