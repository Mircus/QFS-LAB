"""
Tests for the qmatrix package.

Run with: pytest tests/ -v
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qmatrix.core import DensityMatrix, QuantumFuzzySet, QMatrix
from qmatrix.categorical import (
    QuantumChannel,
    QFSMorphism,
    identity_morphism,
    tensor_product_qfs,
    admits_frobenius_algebra,
    classical_membership_values,
)
from qmatrix.information import (
    fidelity,
    bures_distance,
    trace_distance,
    holevo_information,
    similarity_matrix,
)


# ======================================================================
# DensityMatrix
# ======================================================================

class TestDensityMatrix:
    def test_valid_qubit(self):
        rho = DensityMatrix([[0.7, 0.3], [0.3, 0.3]])
        assert rho.dim == 2
        assert abs(rho.purity - (0.49 + 0.09 + 0.09 + 0.09)) < 1e-8

    def test_pure_state(self):
        # |+⟩ = (|0⟩ + |1⟩)/√2
        psi = np.array([1, 1]) / np.sqrt(2)
        rho = DensityMatrix.from_pure_state(psi)
        assert rho.is_pure
        assert abs(rho.purity - 1.0) < 1e-8

    def test_maximally_mixed(self):
        rho = DensityMatrix.maximally_mixed(2)
        assert abs(rho.purity - 0.5) < 1e-8
        assert abs(rho.von_neumann_entropy - 1.0) < 1e-8  # 1 bit

    def test_bloch_vector_roundtrip(self):
        r = np.array([0.3, -0.4, 0.5])
        rho = DensityMatrix.from_bloch_vector(r)
        r_back = rho.bloch_vector
        assert_allclose(r, r_back, atol=1e-10)

    def test_membership_value(self):
        # |1⟩ state → membership = 1
        rho = DensityMatrix([[0, 0], [0, 1]])
        assert abs(rho.membership_value - 1.0) < 1e-10
        # |0⟩ state → membership = 0
        rho = DensityMatrix([[1, 0], [0, 0]])
        assert abs(rho.membership_value) < 1e-10

    def test_coherence(self):
        # Diagonal state has zero coherence
        rho = DensityMatrix([[0.6, 0], [0, 0.4]])
        assert abs(rho.coherence_l1) < 1e-10
        # Off-diagonal state has positive coherence
        rho = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])
        assert rho.coherence_l1 > 0.9

    def test_rejects_non_hermitian(self):
        with pytest.raises(ValueError, match="Hermitian"):
            DensityMatrix([[1, 1], [0, 0]])

    def test_rejects_non_unit_trace(self):
        with pytest.raises(ValueError, match="unit trace"):
            DensityMatrix([[0.5, 0], [0, 0.3]])

    def test_rejects_non_positive(self):
        with pytest.raises(ValueError, match="positive semidefinite"):
            DensityMatrix([[2, 0], [0, -1]])


# ======================================================================
# QuantumFuzzySet
# ======================================================================

class TestQuantumFuzzySet:
    @pytest.fixture
    def cat_dog_pet(self):
        """The running example from Section 5."""
        return QuantumFuzzySet({
            "cat": DensityMatrix([[0.7, 0.3], [0.3, 0.3]]),
            "dog": DensityMatrix([[0.4, 0.2], [0.2, 0.6]]),
            "pet": DensityMatrix([[0.5, 0.1], [0.1, 0.5]]),
        })

    def test_index_set(self, cat_dog_pet):
        assert cat_dog_pet.index_set == {"cat", "dog", "pet"}

    def test_membership_values(self, cat_dog_pet):
        mv = cat_dog_pet.membership_values()
        assert abs(mv["cat"] - 0.3) < 1e-10
        assert abs(mv["dog"] - 0.6) < 1e-10
        assert abs(mv["pet"] - 0.5) < 1e-10

    def test_not_classical(self, cat_dog_pet):
        assert not cat_dog_pet.is_classical()

    def test_decoherence_makes_classical(self, cat_dog_pet):
        classical = cat_dog_pet.decohere()
        assert classical.is_classical()
        mv = classical.membership_values()
        assert abs(mv["cat"] - 0.3) < 1e-10

    def test_classical_qfs(self):
        """A QFS that is already classical."""
        qfs = QuantumFuzzySet({
            "a": DensityMatrix([[0.7, 0], [0, 0.3]]),
            "b": DensityMatrix([[0.2, 0], [0, 0.8]]),
        })
        assert qfs.is_classical()


# ======================================================================
# QMatrix
# ======================================================================

class TestQMatrix:
    def test_bell_state(self):
        """Two-qubit Bell state |Φ+⟩ = (|00⟩ + |11⟩)/√2."""
        psi = np.array([1, 0, 0, 1]) / np.sqrt(2)
        qm = QMatrix.from_pure_state(psi, [2, 2], ["A", "B"])

        rho_a = qm.section("A")
        rho_b = qm.section("B")

        # Each subsystem is maximally mixed
        assert abs(rho_a.purity - 0.5) < 1e-8
        assert abs(rho_b.purity - 0.5) < 1e-8

        # Mutual information is 2 bits (maximal for qubits)
        mi = qm.mutual_information("A", "B")
        assert abs(mi - 2.0) < 1e-6

    def test_product_state(self):
        """Product state |0⟩|1⟩ — no entanglement."""
        psi = np.array([0, 1, 0, 0])  # |01⟩
        qm = QMatrix.from_pure_state(psi, [2, 2], ["A", "B"])

        rho_a = qm.section("A")
        rho_b = qm.section("B")

        assert rho_a.is_pure
        assert rho_b.is_pure
        assert abs(rho_a.membership_value - 0.0) < 1e-10  # |0⟩
        assert abs(rho_b.membership_value - 1.0) < 1e-10  # |1⟩

    def test_abc_entangled(self):
        """The ABC state from Section 7.3.

        |Ψ⟩ = (|000⟩ + |110⟩ + |101⟩)/√3
        A is correlated with both B and C; B and C are also correlated
        (via the shared |1⟩_A branch).
        """
        psi = np.zeros(8)
        psi[0b000] = 1  # |000⟩
        psi[0b110] = 1  # |110⟩
        psi[0b101] = 1  # |101⟩
        psi = psi / np.linalg.norm(psi)
        qm = QMatrix.from_pure_state(psi, [2, 2, 2], ["A", "B", "C"])

        mi_ab = qm.mutual_information("A", "B")
        mi_ac = qm.mutual_information("A", "C")
        mi_bc = qm.mutual_information("B", "C")

        # A is correlated with both B and C
        assert mi_ab > 0.8
        assert mi_ac > 0.8
        # B and C are also correlated (tripartite entanglement)
        assert mi_bc > 0.0

    def test_extract_qfs(self):
        psi = np.array([1, 0, 0, 1]) / np.sqrt(2)
        qm = QMatrix.from_pure_state(psi, [2, 2], ["A", "B"])
        qfs = qm.extract_qfs()
        assert "A" in qfs
        assert "B" in qfs


# ======================================================================
# Categorical structure
# ======================================================================

class TestQuantumChannel:
    def test_identity(self):
        ch = QuantumChannel.identity(2)
        rho = DensityMatrix([[0.7, 0.3], [0.3, 0.3]])
        result = ch(rho)
        assert result == rho

    def test_unitary(self):
        # Pauli X
        X = np.array([[0, 1], [1, 0]])
        ch = QuantumChannel.unitary(X)
        assert ch.is_unitary()
        rho = DensityMatrix([[1, 0], [0, 0]])  # |0⟩
        result = ch(rho)
        assert abs(result.membership_value - 1.0) < 1e-10  # now |1⟩

    def test_decoherence_channel(self):
        ch = QuantumChannel.decoherence(2)
        rho = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])  # |+⟩
        result = ch(rho)
        assert result.is_diagonal_in_basis()
        assert abs(result.coherence_l1) < 1e-10

    def test_composition(self):
        X = np.array([[0, 1], [1, 0]])
        ch1 = QuantumChannel.unitary(X)
        ch2 = QuantumChannel.unitary(X)
        ch_composed = ch2.compose(ch1)  # X² = I
        rho = DensityMatrix([[0.7, 0.2], [0.2, 0.3]])
        assert ch_composed(rho) == rho

    def test_inverse(self):
        H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        ch = QuantumChannel.unitary(H)
        ch_inv = ch.inverse()
        rho = DensityMatrix([[0.6, 0.1], [0.1, 0.4]])
        result = ch_inv(ch(rho))
        assert_allclose(result.matrix, rho.matrix, atol=1e-10)

    def test_non_unitary_no_inverse(self):
        ch = QuantumChannel.decoherence(2)
        assert not ch.is_unitary()
        with pytest.raises(ValueError, match="unitary"):
            ch.inverse()


class TestQFSMorphism:
    def test_identity_morphism(self):
        qfs = QuantumFuzzySet({
            "a": DensityMatrix([[0.7, 0], [0, 0.3]]),
            "b": DensityMatrix([[0.4, 0], [0, 0.6]]),
        })
        m = identity_morphism(qfs)
        assert m.source is qfs
        assert m.target is qfs

    def test_unitary_morphism(self):
        rho_a = DensityMatrix([[1, 0], [0, 0]])
        rho_b = DensityMatrix([[0, 0], [0, 1]])
        source = QuantumFuzzySet({"a": rho_a, "b": rho_b})
        target = QuantumFuzzySet({"x": rho_b, "y": rho_a})
        X = np.array([[0, 1], [1, 0]])
        ch = QuantumChannel.unitary(X)
        m = QFSMorphism(source, target, {"a": "x", "b": "y"}, ch)
        assert m.is_isomorphism()

    def test_dagger(self):
        rho_0 = DensityMatrix([[1, 0], [0, 0]])
        rho_1 = DensityMatrix([[0, 0], [0, 1]])
        source = QuantumFuzzySet({"a": rho_0, "b": rho_1})
        target = QuantumFuzzySet({"x": rho_1, "y": rho_0})
        X = np.array([[0, 1], [1, 0]])
        m = QFSMorphism(source, target, {"a": "x", "b": "y"},
                        QuantumChannel.unitary(X))
        m_dag = m.dagger()
        assert m_dag.set_map == {"x": "a", "y": "b"}

    def test_invalid_morphism_rejected(self):
        rho = DensityMatrix([[0.5, 0], [0, 0.5]])
        source = QuantumFuzzySet({"a": rho})
        target = QuantumFuzzySet({"x": DensityMatrix([[1, 0], [0, 0]])})
        with pytest.raises(ValueError, match="Morphism condition"):
            QFSMorphism(source, target, {"a": "x"},
                        QuantumChannel.identity(2))


class TestTensorProduct:
    def test_tensor_product_qfs(self):
        a = QuantumFuzzySet({
            "x": DensityMatrix([[1, 0], [0, 0]]),
        })
        b = QuantumFuzzySet({
            "y": DensityMatrix([[0, 0], [0, 1]]),
        })
        ab = tensor_product_qfs(a, b)
        assert "(x,y)" in ab
        expected = np.kron(
            np.array([[1, 0], [0, 0]]),
            np.array([[0, 0], [0, 1]])
        )
        assert_allclose(ab["(x,y)"].matrix, expected)


class TestFrobeniusAlgebra:
    def test_classical_admits_frobenius(self):
        """Diagonal states → admits Frobenius (Theorem 1, ⇐)."""
        qfs = QuantumFuzzySet({
            "a": DensityMatrix([[0.7, 0], [0, 0.3]]),
            "b": DensityMatrix([[0.2, 0], [0, 0.8]]),
            "c": DensityMatrix([[0.5, 0], [0, 0.5]]),
        })
        admits, basis = admits_frobenius_algebra(qfs)
        assert admits
        assert basis is not None

    def test_quantum_rejects_frobenius(self):
        """Non-commuting states → no Frobenius (Theorem 1, ⇒)."""
        # These don't commute
        qfs = QuantumFuzzySet({
            "a": DensityMatrix([[0.7, 0.3], [0.3, 0.3]]),
            "b": DensityMatrix([[0.5, 0.5j], [-0.5j, 0.5]]),
        })
        admits, basis = admits_frobenius_algebra(qfs)
        assert not admits

    def test_commuting_but_not_computational_basis(self):
        """States diagonal in a rotated basis still admit Frobenius."""
        # Both diagonal in the Hadamard basis
        H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        rho1 = H @ np.diag([0.7, 0.3]) @ H.conj().T
        rho2 = H @ np.diag([0.4, 0.6]) @ H.conj().T
        qfs = QuantumFuzzySet({
            "a": DensityMatrix(rho1),
            "b": DensityMatrix(rho2),
        })
        admits, basis = admits_frobenius_algebra(qfs)
        assert admits

    def test_classical_membership_values(self):
        qfs = QuantumFuzzySet({
            "cat": DensityMatrix([[0.7, 0.3], [0.3, 0.3]]),
            "dog": DensityMatrix([[0.4, 0.2], [0.2, 0.6]]),
        })
        mv = classical_membership_values(qfs)
        assert abs(mv["cat"] - 0.3) < 1e-10
        assert abs(mv["dog"] - 0.6) < 1e-10


# ======================================================================
# Information measures
# ======================================================================

class TestInformation:
    def test_fidelity_same_state(self):
        rho = DensityMatrix([[0.7, 0.3], [0.3, 0.3]])
        assert abs(fidelity(rho, rho) - 1.0) < 1e-8

    def test_fidelity_orthogonal(self):
        rho0 = DensityMatrix([[1, 0], [0, 0]])
        rho1 = DensityMatrix([[0, 0], [0, 1]])
        assert abs(fidelity(rho0, rho1)) < 1e-8

    def test_fidelity_symmetric(self):
        rho = DensityMatrix([[0.7, 0.3], [0.3, 0.3]])
        sigma = DensityMatrix([[0.4, 0.2], [0.2, 0.6]])
        assert abs(fidelity(rho, sigma) - fidelity(sigma, rho)) < 1e-8

    def test_bures_triangle_inequality(self):
        rho = DensityMatrix([[1, 0], [0, 0]])
        sigma = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])
        tau = DensityMatrix([[0, 0], [0, 1]])
        d_rs = bures_distance(rho, sigma)
        d_st = bures_distance(sigma, tau)
        d_rt = bures_distance(rho, tau)
        assert d_rt <= d_rs + d_st + 1e-8

    def test_holevo_pure_ensemble(self):
        """Holevo info of orthogonal pure states equals mixing entropy."""
        rho0 = DensityMatrix([[1, 0], [0, 0]])
        rho1 = DensityMatrix([[0, 0], [0, 1]])
        chi = holevo_information([(0.5, rho0), (0.5, rho1)])
        assert abs(chi - 1.0) < 1e-8  # 1 bit

    def test_holevo_identical_states(self):
        """Holevo info is zero when all states are the same."""
        rho = DensityMatrix([[0.5, 0.5], [0.5, 0.5]])
        chi = holevo_information([(0.5, rho), (0.5, rho)])
        assert abs(chi) < 1e-8

    def test_similarity_matrix(self):
        qfs = QuantumFuzzySet({
            "a": DensityMatrix([[1, 0], [0, 0]]),
            "b": DensityMatrix([[0, 0], [0, 1]]),
        })
        F_mat, labels = similarity_matrix(qfs)
        assert F_mat.shape == (2, 2)
        assert_allclose(np.diag(F_mat), [1.0, 1.0], atol=1e-8)
        assert abs(F_mat[0, 1]) < 1e-8  # orthogonal states
