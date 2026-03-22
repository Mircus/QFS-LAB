"""
qmatrix.categorical
===================

Categorical structure of Quantum Fuzzy Sets.

Implements:
- QFSMorphism: morphisms (f, Φ) in the category QFS
- Composition, identity, tensor product
- Dagger on isomorphisms (unitary channels only)
- Classicality diagnostics via pairwise commutativity
- Decoherence channel and induced classical reduction
"""

import numpy as np
from typing import Callable, Dict, Optional, Tuple
from .core import DensityMatrix, QuantumFuzzySet


# --- Quantum Channels (CPTP maps) ---

class QuantumChannel:
    """A completely positive trace-preserving (CPTP) map.

    Represented by Kraus operators {A_k}: Φ(ρ) = Σ_k A_k ρ A_k†.
    The completeness relation Σ_k A_k† A_k = I guarantees trace preservation.

    Parameters
    ----------
    kraus_ops : list of array_like
        Kraus operators satisfying Σ_k A_k† A_k = I.
    input_dim : int
        Dimension of input Hilbert space.
    output_dim : int
        Dimension of output Hilbert space.
    """

    def __init__(self, kraus_ops: list, input_dim: int = None,
                 output_dim: int = None, atol: float = 1e-8):
        self._kraus = [np.array(A, dtype=complex) for A in kraus_ops]
        if not self._kraus:
            raise ValueError("Must provide at least one Kraus operator")

        self._input_dim = input_dim or self._kraus[0].shape[1]
        self._output_dim = output_dim or self._kraus[0].shape[0]
        self._atol = atol

        for A in self._kraus:
            if A.shape != (self._output_dim, self._input_dim):
                raise ValueError(
                    f"Kraus operator shape {A.shape} inconsistent with "
                    f"dims ({self._output_dim}, {self._input_dim})"
                )
        self._validate_trace_preserving()

    def _validate_trace_preserving(self):
        """Check Σ_k A_k† A_k = I."""
        total = sum(A.conj().T @ A for A in self._kraus)
        if not np.allclose(total, np.eye(self._input_dim), atol=self._atol):
            raise ValueError("Kraus operators do not satisfy trace-preservation")

    @property
    def input_dim(self) -> int:
        return self._input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def kraus_operators(self) -> list:
        return [A.copy() for A in self._kraus]

    def __call__(self, rho: DensityMatrix) -> DensityMatrix:
        """Apply the channel: Φ(ρ) = Σ_k A_k ρ A_k†."""
        if rho.dim != self._input_dim:
            raise ValueError(
                f"Input dimension mismatch: channel expects {self._input_dim}, "
                f"got {rho.dim}"
            )
        rho_mat = rho.matrix
        result = sum(A @ rho_mat @ A.conj().T for A in self._kraus)
        return DensityMatrix(result)

    def compose(self, other: "QuantumChannel") -> "QuantumChannel":
        """Compose channels: (self ∘ other)(ρ) = self(other(ρ)).

        Kraus operators of the composition are {A_i B_j}.
        """
        if self._input_dim != other._output_dim:
            raise ValueError("Dimension mismatch for composition")
        new_kraus = [A @ B for A in self._kraus for B in other._kraus]
        return QuantumChannel(new_kraus, other._input_dim, self._output_dim)

    def tensor(self, other: "QuantumChannel") -> "QuantumChannel":
        """Tensor product of channels: (Φ ⊗ Ψ)(ρ) = Σ (A_i ⊗ B_j) ρ (A_i ⊗ B_j)†."""
        new_kraus = [np.kron(A, B) for A in self._kraus for B in other._kraus]
        return QuantumChannel(
            new_kraus,
            self._input_dim * other._input_dim,
            self._output_dim * other._output_dim,
        )

    def is_unitary(self, atol: float = 1e-8) -> bool:
        """Check if the channel is a unitary channel (single Kraus operator)."""
        if len(self._kraus) != 1:
            return False
        U = self._kraus[0]
        return (np.allclose(U @ U.conj().T, np.eye(self._output_dim), atol=atol)
                and np.allclose(U.conj().T @ U, np.eye(self._input_dim), atol=atol))

    def inverse(self) -> "QuantumChannel":
        """Inverse channel (defined only for unitary channels)."""
        if not self.is_unitary():
            raise ValueError(
                "Only unitary channels have CPTP inverses"
            )
        U_dag = self._kraus[0].conj().T
        return QuantumChannel([U_dag], self._output_dim, self._input_dim)

    @staticmethod
    def identity(dim: int) -> "QuantumChannel":
        """The identity channel."""
        return QuantumChannel([np.eye(dim)], dim, dim)

    @staticmethod
    def unitary(U: np.ndarray) -> "QuantumChannel":
        """A unitary channel Φ(ρ) = UρU†."""
        U = np.array(U, dtype=complex)
        return QuantumChannel([U])

    @staticmethod
    def decoherence(dim: int, basis: np.ndarray = None) -> "QuantumChannel":
        """Decoherence channel in the given basis.

        D(ρ) = Σ_i |e_i⟩⟨e_i| ρ |e_i⟩⟨e_i|
        """
        if basis is None:
            basis = np.eye(dim)
        kraus = []
        for i in range(dim):
            e_i = basis[:, i:i+1]
            kraus.append(e_i @ e_i.conj().T)
        return QuantumChannel(kraus, dim, dim)

    def __repr__(self) -> str:
        kind = "unitary" if self.is_unitary() else f"{len(self._kraus)}-Kraus"
        return f"QuantumChannel({self._input_dim}→{self._output_dim}, {kind})"


# --- QFS Morphisms ---

class QFSMorphism:
    """A morphism (f, Φ): (X, μ_X) → (Y, μ_Y) in the category QFS.

    Satisfies: Φ(μ_X(x)) = μ_Y(f(x)) for all x ∈ X.

    Parameters
    ----------
    source : QuantumFuzzySet
        Domain (X, μ_X).
    target : QuantumFuzzySet
        Codomain (Y, μ_Y).
    f : dict
        The set-level map f: X → Y, given as {x: f(x)}.
    channel : QuantumChannel
        The CPTP map Φ.
    """

    def __init__(self, source: QuantumFuzzySet, target: QuantumFuzzySet,
                 f: Dict[str, str], channel: QuantumChannel,
                 atol: float = 1e-8):
        self._source = source
        self._target = target
        self._f = dict(f)
        self._channel = channel
        self._atol = atol
        self._validate()

    def _validate(self):
        """Verify the morphism condition (Equation 1)."""
        for x in self._source:
            fx = self._f.get(x)
            if fx is None:
                raise ValueError(f"f is not defined on element '{x}'")
            if fx not in self._target:
                raise ValueError(f"f({x}) = {fx} is not in target index set")

            phi_mu_x = self._channel(self._source[x])
            mu_y_fx = self._target[fx]

            if not np.allclose(phi_mu_x.matrix, mu_y_fx.matrix, atol=self._atol):
                raise ValueError(
                    f"Morphism condition violated at x='{x}': "
                    f"Φ(μ_X({x})) ≠ μ_Y(f({x}))"
                )

    @property
    def source(self) -> QuantumFuzzySet:
        return self._source

    @property
    def target(self) -> QuantumFuzzySet:
        return self._target

    @property
    def set_map(self) -> Dict[str, str]:
        return dict(self._f)

    @property
    def channel(self) -> QuantumChannel:
        return self._channel

    def compose(self, other: "QFSMorphism") -> "QFSMorphism":
        """Compose morphisms: (self) ∘ (other).

        If other: A → B and self: B → C, result: A → C.
        (g, Ψ) ∘ (f, Φ) = (g∘f, Ψ∘Φ)
        """
        new_f = {x: self._f[other._f[x]] for x in other._source}
        new_channel = self._channel.compose(other._channel)
        return QFSMorphism(other._source, self._target, new_f, new_channel)

    def is_isomorphism(self) -> bool:
        """Check if this morphism is an isomorphism (bijective f, unitary Φ)."""
        # f must be bijective
        values = list(self._f.values())
        if len(values) != len(set(values)):
            return False
        if set(values) != self._target.index_set:
            return False
        return self._channel.is_unitary()

    def dagger(self) -> "QFSMorphism":
        """Dagger (adjoint) of an isomorphism.

        (f, Φ)† = (f⁻¹, Φ⁻¹)
        Only defined for isomorphisms (f bijective, Φ unitary).
        """
        if not self.is_isomorphism():
            raise ValueError(
                "Dagger is only defined for isomorphisms "
                "(f bijective, Φ unitary)"
            )
        f_inv = {v: k for k, v in self._f.items()}
        channel_inv = self._channel.inverse()
        return QFSMorphism(self._target, self._source, f_inv, channel_inv)

    def __repr__(self) -> str:
        return (f"QFSMorphism({self._source} → {self._target}, "
                f"channel={self._channel})")


def identity_morphism(qfs: QuantumFuzzySet) -> QFSMorphism:
    """The identity morphism on a QFS object."""
    f = {x: x for x in qfs}
    channel = QuantumChannel.identity(qfs.dim)
    return QFSMorphism(qfs, qfs, f, channel)


def tensor_product_qfs(a: QuantumFuzzySet,
                       b: QuantumFuzzySet) -> QuantumFuzzySet:
    """Tensor product of QFS objects.

    (X, μ_X) ⊗ (Y, μ_Y) = (X × Y, μ_{X⊗Y})
    where μ_{X⊗Y}(x,y) = μ_X(x) ⊗ μ_Y(y).
    """
    embeddings = {}
    for x in a:
        for y in b:
            label = f"({x},{y})"
            rho_tensor = np.kron(a[x].matrix, b[y].matrix)
            embeddings[label] = DensityMatrix(rho_tensor)
    return QuantumFuzzySet(embeddings)


def tensor_product_morphism(phi: QFSMorphism,
                            psi: QFSMorphism) -> QFSMorphism:
    """Tensor product of QFS morphisms.

    (f, Φ) ⊗ (g, Ψ) = (f × g, Φ ⊗ Ψ)
    """
    source = tensor_product_qfs(phi.source, psi.source)
    target = tensor_product_qfs(phi.target, psi.target)

    new_f = {}
    for x in phi.source:
        for y in psi.source:
            new_f[f"({x},{y})"] = f"({phi.set_map[x]},{psi.set_map[y]})"

    new_channel = phi.channel.tensor(psi.channel)
    return QFSMorphism(source, target, new_f, new_channel)


# --- Classicality Test via Pairwise Commutativity ---

def is_classical(qfs: QuantumFuzzySet,
                  atol: float = 1e-8) -> Tuple[bool, Optional[np.ndarray]]:
    """Test whether a QFS is classical (all sections simultaneously diagonalizable).

    A QFS is classical iff all sections pairwise commute.
    Returns (bool, basis) where basis is the common eigenbasis
    if it exists.

    Parameters
    ----------
    qfs : QuantumFuzzySet
        The quantum fuzzy set to test.
    atol : float
        Tolerance for commutativity and diagonality checks.

    Returns
    -------
    is_classical : bool
        True if all sections pairwise commute.
    basis : ndarray or None
        The common eigenbasis, if it exists.
    """
    matrices = [qfs[label].matrix for label in sorted(qfs.index_set)]

    if len(matrices) == 0:
        return True, None

    # Check pairwise commutativity (necessary for simultaneous diagonalization)
    for i in range(len(matrices)):
        for j in range(i + 1, len(matrices)):
            commutator = matrices[i] @ matrices[j] - matrices[j] @ matrices[i]
            if not np.allclose(commutator, 0, atol=atol):
                return False, None

    # All commute → simultaneously diagonalizable.
    # Diagonalize the first non-trivial one to get the basis.
    eigenvalues, eigenvectors = np.linalg.eigh(matrices[0])

    # Verify all are diagonal in this basis
    for rho in matrices:
        rotated = eigenvectors.conj().T @ rho @ eigenvectors
        off_diag = rotated - np.diag(np.diag(rotated))
        if not np.allclose(off_diag, 0, atol=atol):
            return False, None

    return True, eigenvectors


def classical_membership_values(qfs: QuantumFuzzySet) -> Dict[str, float]:
    """Extract classical membership values via decoherence.

    Applies the decoherence channel in the computational basis
    and returns μ(x) = ⟨1|ρ_x|1⟩.
    """
    return qfs.decohere().membership_values()


def admits_frobenius_algebra(qfs: QuantumFuzzySet,
                             atol: float = 1e-8) -> Tuple[bool, Optional[np.ndarray]]:
    """Legacy alias for ``is_classical``.

    .. deprecated::
        This function checks classicality via pairwise commutativity
        and does not construct an internal Frobenius algebra.
        Use ``is_classical`` instead.
    """
    import warnings
    warnings.warn(
        "admits_frobenius_algebra is deprecated; use is_classical instead",
        DeprecationWarning,
        stacklevel=2,
    )
    return is_classical(qfs, atol=atol)
