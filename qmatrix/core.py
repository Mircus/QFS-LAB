"""
qmatrix.core
============

Core data structures for the Q-Matrix framework.

Implements:
- DensityMatrix: validated wrapper around 2D numpy arrays
- QuantumFuzzySet: a semantic embedding X → D(H)
- QMatrix: a global density matrix from which QFS sections are extracted
"""

import numpy as np
from numpy.typing import ArrayLike
from typing import Dict, List, Optional, Set, Tuple


class DensityMatrix:
    """A density matrix ρ ∈ D(H).

    Validates: Hermiticity, positive semidefiniteness, unit trace.

    Parameters
    ----------
    matrix : array_like
        A square matrix representing ρ.
    atol : float
        Absolute tolerance for validation checks.
    """

    def __init__(self, matrix: ArrayLike, atol: float = 1e-8):
        self._rho = np.array(matrix, dtype=complex)
        self._atol = atol
        self._validate()

    def _validate(self):
        rho = self._rho
        if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
            raise ValueError(f"Density matrix must be square, got shape {rho.shape}")
        # Hermiticity
        if not np.allclose(rho, rho.conj().T, atol=self._atol):
            raise ValueError("Density matrix must be Hermitian")
        # Positive semidefiniteness
        eigenvalues = np.linalg.eigvalsh(rho)
        if np.any(eigenvalues < -self._atol):
            raise ValueError(
                f"Density matrix must be positive semidefinite, "
                f"got eigenvalues {eigenvalues}"
            )
        # Unit trace
        tr = np.trace(rho).real
        if abs(tr - 1.0) > self._atol:
            raise ValueError(f"Density matrix must have unit trace, got {tr}")

    @property
    def matrix(self) -> np.ndarray:
        """The raw numpy matrix."""
        return self._rho.copy()

    @property
    def dim(self) -> int:
        """Hilbert space dimension."""
        return self._rho.shape[0]

    @property
    def purity(self) -> float:
        """Tr(ρ²). Equals 1 for pure states, 1/d for maximally mixed."""
        return np.real(np.trace(self._rho @ self._rho))

    @property
    def is_pure(self) -> bool:
        """Whether ρ is a pure state (purity ≈ 1)."""
        return abs(self.purity - 1.0) < self._atol

    @property
    def von_neumann_entropy(self) -> float:
        """S(ρ) = -Tr(ρ log ρ)."""
        eigenvalues = np.linalg.eigvalsh(self._rho)
        eigenvalues = eigenvalues[eigenvalues > 1e-15]
        return -np.sum(eigenvalues * np.log2(eigenvalues))

    @property
    def bloch_vector(self) -> Optional[np.ndarray]:
        """Bloch vector for qubit states. None if dim ≠ 2."""
        if self.dim != 2:
            return None
        sigma_x = np.array([[0, 1], [1, 0]])
        sigma_y = np.array([[0, -1j], [1j, 0]])
        sigma_z = np.array([[1, 0], [0, -1]])
        rx = np.real(np.trace(self._rho @ sigma_x))
        ry = np.real(np.trace(self._rho @ sigma_y))
        rz = np.real(np.trace(self._rho @ sigma_z))
        return np.array([rx, ry, rz])

    @property
    def membership_value(self) -> float:
        """Fuzzy membership μ_A(x) = Tr(ρ |1⟩⟨1|) for qubit states."""
        if self.dim != 2:
            raise ValueError("Membership value defined only for qubit states")
        return np.real(self._rho[1, 1])

    @property
    def coherence_l1(self) -> float:
        """ℓ₁-norm of coherence: C(ρ) = Σ_{i≠j} |ρ_ij|."""
        off_diag = self._rho - np.diag(np.diag(self._rho))
        return np.sum(np.abs(off_diag))

    def is_diagonal_in_basis(self, basis: Optional[np.ndarray] = None,
                              atol: float = 1e-8) -> bool:
        """Check if ρ is diagonal in the given basis (default: computational)."""
        if basis is not None:
            U = np.array(basis)
            rho_rotated = U.conj().T @ self._rho @ U
        else:
            rho_rotated = self._rho
        off_diag = rho_rotated - np.diag(np.diag(rho_rotated))
        return np.allclose(off_diag, 0, atol=atol)

    def __repr__(self) -> str:
        return f"DensityMatrix(dim={self.dim}, purity={self.purity:.4f})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, DensityMatrix):
            return NotImplemented
        return np.allclose(self._rho, other._rho, atol=self._atol)

    @staticmethod
    def from_pure_state(psi: ArrayLike) -> "DensityMatrix":
        """Construct |ψ⟩⟨ψ| from a state vector."""
        psi = np.array(psi, dtype=complex).reshape(-1, 1)
        psi = psi / np.linalg.norm(psi)
        return DensityMatrix(psi @ psi.conj().T)

    @staticmethod
    def maximally_mixed(dim: int) -> "DensityMatrix":
        """The maximally mixed state I/d."""
        return DensityMatrix(np.eye(dim) / dim)

    @staticmethod
    def from_bloch_vector(r: ArrayLike) -> "DensityMatrix":
        """Construct a qubit state from a Bloch vector (rx, ry, rz)."""
        r = np.array(r, dtype=float)
        if r.shape != (3,):
            raise ValueError("Bloch vector must have 3 components")
        if np.linalg.norm(r) > 1.0 + 1e-10:
            raise ValueError(f"Bloch vector norm must be ≤ 1, got {np.linalg.norm(r)}")
        sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
        sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
        rho = 0.5 * (np.eye(2) + r[0]*sigma_x + r[1]*sigma_y + r[2]*sigma_z)
        return DensityMatrix(rho)


class QuantumFuzzySet:
    """A Quantum Fuzzy Set: a function μ: X → D(H).

    Parameters
    ----------
    embeddings : dict
        Mapping from semantic labels to DensityMatrix objects.
    """

    def __init__(self, embeddings: Dict[str, DensityMatrix]):
        if not embeddings:
            raise ValueError("Embeddings must be non-empty")
        dims = {dm.dim for dm in embeddings.values()}
        if len(dims) > 1:
            raise ValueError(f"All density matrices must have same dimension, got {dims}")
        self._embeddings = dict(embeddings)
        self._dim = dims.pop()

    @property
    def index_set(self) -> Set[str]:
        """The semantic index set X."""
        return set(self._embeddings.keys())

    @property
    def dim(self) -> int:
        """Hilbert space dimension."""
        return self._dim

    def __getitem__(self, label: str) -> DensityMatrix:
        return self._embeddings[label]

    def __contains__(self, label: str) -> bool:
        return label in self._embeddings

    def __len__(self) -> int:
        return len(self._embeddings)

    def __iter__(self):
        return iter(self._embeddings)

    def membership_values(self) -> Dict[str, float]:
        """Classical membership values for qubit QFS."""
        return {label: dm.membership_value for label, dm in self._embeddings.items()}

    def coherences(self) -> Dict[str, float]:
        """ℓ₁ coherence for each section."""
        return {label: dm.coherence_l1 for label, dm in self._embeddings.items()}

    def is_classical(self, basis: Optional[np.ndarray] = None,
                     atol: float = 1e-8) -> bool:
        """Check whether all sections are diagonal in a common basis."""
        return all(
            dm.is_diagonal_in_basis(basis, atol)
            for dm in self._embeddings.values()
        )

    def decohere(self, basis: Optional[np.ndarray] = None) -> "QuantumFuzzySet":
        """Apply basis-dependent decoherence to each section.

        Returns a new QFS whose sections are diagonal — a classical fuzzy set.
        """
        new_embeddings = {}
        for label, dm in self._embeddings.items():
            rho = dm.matrix
            if basis is not None:
                U = np.array(basis)
                rho = U.conj().T @ rho @ U
                rho_decohered = np.diag(np.diag(rho))
                rho_decohered = U @ rho_decohered @ U.conj().T
            else:
                rho_decohered = np.diag(np.diag(rho))
            new_embeddings[label] = DensityMatrix(rho_decohered)
        return QuantumFuzzySet(new_embeddings)

    def __repr__(self) -> str:
        labels = ", ".join(sorted(self._embeddings.keys()))
        return f"QuantumFuzzySet(X={{{labels}}}, dim={self._dim})"


class QMatrix:
    """The Q-Matrix: a global density matrix from which QFS sections emerge.

    Parameters
    ----------
    rho_global : DensityMatrix
        The global density matrix on H_global.
    subsystem_dims : list of int
        Dimensions of each subsystem.
    labels : list of str
        Semantic labels for each subsystem.
    """

    def __init__(self, rho_global: DensityMatrix,
                 subsystem_dims: List[int],
                 labels: List[str]):
        expected_dim = 1
        for d in subsystem_dims:
            expected_dim *= d
        if rho_global.dim != expected_dim:
            raise ValueError(
                f"Global dimension {rho_global.dim} doesn't match "
                f"product of subsystem dims {subsystem_dims} = {expected_dim}"
            )
        if len(subsystem_dims) != len(labels):
            raise ValueError("Number of subsystem dims must match number of labels")
        self._rho_global = rho_global
        self._subsystem_dims = list(subsystem_dims)
        self._labels = list(labels)

    @property
    def rho_global(self) -> DensityMatrix:
        return self._rho_global

    @property
    def labels(self) -> List[str]:
        return list(self._labels)

    @property
    def n_subsystems(self) -> int:
        return len(self._labels)

    def section(self, label: str) -> DensityMatrix:
        """Extract the local section ρ_x = Tr_{\\bar{x}}(ρ_global) via partial trace."""
        idx = self._labels.index(label)
        return self._partial_trace_complement(idx)

    def _partial_trace_complement(self, keep_idx: int) -> DensityMatrix:
        """Partial trace over all subsystems except keep_idx."""
        rho = self._rho_global.matrix
        n = len(self._subsystem_dims)
        dims = self._subsystem_dims
        d_keep = dims[keep_idx]

        # Use the explicit sum approach for reliability.
        # Reshape ρ into a tensor with indices (i1,i2,...,in, j1,j2,...,jn)
        # and sum over all pairs (ik, jk) with ik=jk for k ≠ keep_idx.
        total_dim = rho.shape[0]

        # Build the reduced density matrix by iterating over basis states
        # of the complementary subsystems.
        complement_dims = [dims[i] for i in range(n) if i != keep_idx]
        complement_total = 1
        for d in complement_dims:
            complement_total *= d

        result = np.zeros((d_keep, d_keep), dtype=complex)

        for comp_idx in range(complement_total):
            # Convert comp_idx to a multi-index for the complement subsystems
            multi = []
            temp = comp_idx
            for d in reversed(complement_dims):
                multi.append(temp % d)
                temp //= d
            multi.reverse()

            # Build a projector |comp⟩⟨comp| on the complement
            # and contract with ρ to get the (keep_idx)-th block.
            # We need to build the row/col indices into the global space.

            # For each basis state |a⟩ of the kept subsystem and
            # the fixed complement state |c⟩, compute the global index.
            row_indices = []
            for a in range(d_keep):
                # Build the full multi-index
                full_idx = []
                comp_pos = 0
                for k in range(n):
                    if k == keep_idx:
                        full_idx.append(a)
                    else:
                        full_idx.append(multi[comp_pos])
                        comp_pos += 1
                # Convert multi-index to linear index
                linear = 0
                for k in range(n):
                    linear = linear * dims[k] + full_idx[k]
                row_indices.append(linear)

            for a in range(d_keep):
                for b in range(d_keep):
                    result[a, b] += rho[row_indices[a], row_indices[b]]

        return DensityMatrix(result)

    def extract_qfs(self) -> QuantumFuzzySet:
        """Extract the full Quantum Fuzzy Set from the Q-Matrix."""
        embeddings = {label: self.section(label) for label in self._labels}
        return QuantumFuzzySet(embeddings)

    def mutual_information(self, label_a: str, label_b: str) -> float:
        """Quantum mutual information I(A:B) = S(A) + S(B) - S(AB)."""
        rho_a = self.section(label_a)
        rho_b = self.section(label_b)

        # Get joint state by tracing out everything except A and B
        idx_a = self._labels.index(label_a)
        idx_b = self._labels.index(label_b)
        rho_ab = self._partial_trace_to_pair(idx_a, idx_b)

        return (rho_a.von_neumann_entropy
                + rho_b.von_neumann_entropy
                - rho_ab.von_neumann_entropy)

    def _partial_trace_to_pair(self, idx_a: int, idx_b: int) -> DensityMatrix:
        """Partial trace keeping only subsystems idx_a and idx_b."""
        rho = self._rho_global.matrix
        n = len(self._subsystem_dims)
        dims = self._subsystem_dims
        da = dims[idx_a]
        db = dims[idx_b]

        keep = {idx_a, idx_b}
        complement_dims = [dims[i] for i in range(n) if i not in keep]
        complement_total = 1
        for d in complement_dims:
            complement_total *= d

        result = np.zeros((da * db, da * db), dtype=complex)

        for comp_idx in range(complement_total):
            multi = []
            temp = comp_idx
            for d in reversed(complement_dims):
                multi.append(temp % d)
                temp //= d
            multi.reverse()

            row_indices = []
            for a in range(da):
                for b in range(db):
                    full_idx = []
                    comp_pos = 0
                    for k in range(n):
                        if k == idx_a:
                            full_idx.append(a)
                        elif k == idx_b:
                            full_idx.append(b)
                        else:
                            full_idx.append(multi[comp_pos])
                            comp_pos += 1
                    linear = 0
                    for k in range(n):
                        linear = linear * dims[k] + full_idx[k]
                    row_indices.append(linear)

            for i in range(da * db):
                for j in range(da * db):
                    result[i, j] += rho[row_indices[i], row_indices[j]]

        return DensityMatrix(result)

    @staticmethod
    def from_pure_state(psi: ArrayLike, subsystem_dims: List[int],
                        labels: List[str]) -> "QMatrix":
        """Construct a Q-Matrix from a global pure state."""
        dm = DensityMatrix.from_pure_state(psi)
        return QMatrix(dm, subsystem_dims, labels)

    def __repr__(self) -> str:
        labels_str = ", ".join(self._labels)
        return (f"QMatrix(dim={self._rho_global.dim}, "
                f"subsystems=[{labels_str}])")
