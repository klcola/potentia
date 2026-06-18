"""
Original spectral potential distance embedding.

This is the original Stage 3 method using spectral potential distance
and Landmark MDS, based on right eigenvectors.

Optimized version with:
- Analytical classical MDS for landmarks
- True Nyström extension for all points
- Enhanced numerical stability
"""

import numpy as np
from typing import Dict, Optional, Callable
import warnings

from .base import Stage3Embedding


class OriginalEmbedding(Stage3Embedding):
    """
    Original spectral potential distance embedding using Landmark MDS.

    This method uses the right eigenvectors and the spectral potential
    distance defined as:

    D_sp²(i,j) = Σ_k [log(√w_k × |φ_k(i)| + ε) - log(√w_k × |φ_k(j)| + ε)]²

    where w_k = λ_k^t / (1 - λ_k) is the predictive weight.

    The optimized version uses:
    - Analytical classical MDS (eigendecomposition) for landmark embedding
    - True Nyström extension formula for out-of-sample extension
    - Enhanced numerical stability (symmetrization, eigenvalue truncation)

    Parameters
    ----------
    embedding_dim : int, default=2
        Output embedding dimension.
    diffusion_time : int, default=10
        Time horizon for predictive filtering.
    n_landmarks : int, default=5000
        Number of landmarks.
    random_state : int, default=42
        Random seed.
    distance_transform : {'sqrt', 'log1p', None}, default='sqrt'
        Distance transformation to apply before MDS.
    use_signed_log : bool, default=False
        Whether to use signed logarithmic transformation for distance.
    eigenvector_type : {'right', 'left'}, default='right'
        Which eigenvectors to use.
    """

    def __init__(
        self,
        embedding_dim: int = 2,
        diffusion_time: int = 10,
        n_landmarks: int = 5000,
        random_state: int = 42,
        distance_transform: Optional[str] = 'sqrt',
        use_signed_log: bool = False,
        eigenvector_type: str = 'right'
    ):
        super().__init__(embedding_dim, diffusion_time, n_landmarks, random_state)
        self.distance_transform = distance_transform
        self.use_signed_log = use_signed_log
        self.eigenvector_type = eigenvector_type

        # Store for Nyström extension
        self._D_landmarks_sq = None
        self._eigvals_mds = None
        self._eigvecs_mds = None
        self._delta_bar = None

    def compute_embedding(self, spectral_results: Dict) -> np.ndarray:
        """
        Compute embedding using original spectral potential distance.

        Parameters
        ----------
        spectral_results : dict
            Spectral results from Stage 2.

        Returns
        -------
        embedding : np.ndarray
            Low-dimensional embedding.
        """
        n_cells = spectral_results['eigvecs_right'].shape[0]
        n_slow = spectral_results['n_slow_features']

        # Select eigenvector type
        if self.eigenvector_type == 'left':
            eigvecs = spectral_results['eigvecs_left'][:, 1:n_slow + 1]
        else:
            eigvecs = spectral_results['eigvecs_right'][:, 1:n_slow + 1]

        eigvals = spectral_results['eigvals'][1:n_slow + 1]

        # Step 1: Compute spectral importance
        print("Stage 3 (original): Computing spectral importance...")
        self.spectral_importance_ = self._compute_spectral_importance(eigvals, eigvecs)

        # Step 2: Select landmarks
        print("Stage 3 (original): Selecting landmarks...")
        self.landmarks_ = self._select_landmarks(eigvecs, self.spectral_importance_)

        # Step 3: Compute signature vectors
        print("Stage 3 (original): Computing signature vectors...")
        signatures = self._compute_all_signatures(eigvecs, eigvals)

        # Step 4: Compute distances between landmarks
        print("Stage 3 (original): Computing landmark distances...")
        D_landmarks = self._compute_landmark_distances(signatures)

        # Apply distance transformation before MDS
        D_landmarks = self._apply_distance_transform(D_landmarks)

        # Step 5: MDS on landmarks (analytical with eigendecomposition)
        print("Stage 3 (original): Running MDS on landmarks...")
        Y_landmarks = self._landmark_mds(D_landmarks)

        # Step 6: Compute distances from all cells to landmarks
        print("Stage 3 (original): Computing distances to landmarks...")
        D_all_to_landmarks = self._compute_all_to_landmarks_distances(signatures)

        # Apply the same distance transformation
        D_all_to_landmarks = self._apply_distance_transform(D_all_to_landmarks)

        # Step 7: Nyström extension
        print("Stage 3 (original): Extending to all cells...")
        embedding = self._nystrom_extension(D_all_to_landmarks)

        return embedding

    def _compute_all_signatures(
        self,
        eigvecs: np.ndarray,
        eigvals: np.ndarray
    ) -> np.ndarray:
        """
        Compute weighted signature vectors for all cells.

        v_i(k) = √w(λ_k) × φ_k(i)
        where w(λ_k) = λ_k^t / (1 - λ_k)
        """
        # Predictive weight
        weights = (eigvals ** self.diffusion_time) / np.maximum(1 - eigvals, 1e-10)
        sqrt_weights = np.sqrt(weights)

        # Signature vectors
        signatures = eigvecs * sqrt_weights

        return signatures

    def _compute_landmark_distances(self, signatures: np.ndarray) -> np.ndarray:
        """Compute pairwise distances between landmarks."""
        n_landmarks = len(self.landmarks_)
        D = np.zeros((n_landmarks, n_landmarks))

        sig_landmarks = signatures[self.landmarks_]

        for i in range(n_landmarks):
            for j in range(i + 1, n_landmarks):
                d = self._compute_distance(sig_landmarks[i], sig_landmarks[j])
                D[i, j] = d
                D[j, i] = d

        return D

    def _compute_all_to_landmarks_distances(self, signatures: np.ndarray) -> np.ndarray:
        """Compute distances from all cells to landmarks."""
        n_cells = signatures.shape[0]
        n_landmarks = len(self.landmarks_)

        sig_landmarks = signatures[self.landmarks_]
        D_all = np.zeros((n_cells, n_landmarks))

        for i in range(n_cells):
            for j in range(n_landmarks):
                D_all[i, j] = self._compute_distance(signatures[i], sig_landmarks[j])

        return D_all

    def _compute_distance(self, v_i: np.ndarray, v_j: np.ndarray) -> float:
        """Compute spectral potential distance between two signature vectors."""
        epsilon = 1e-8

        if self.use_signed_log:
            # Signed logarithmic transformation
            v_i_trans = np.sign(v_i) * np.log(np.abs(v_i) + epsilon)
            v_j_trans = np.sign(v_j) * np.log(np.abs(v_j) + epsilon)
        else:
            # Apply distance transformation
            if self.distance_transform == 'sqrt':
                v_i_trans = np.sqrt(np.abs(v_i)) * np.sign(v_i)
                v_j_trans = np.sqrt(np.abs(v_j)) * np.sign(v_j)
            elif self.distance_transform == 'log1p':
                v_i_trans = np.log1p(np.abs(v_i)) * np.sign(v_i)
                v_j_trans = np.log1p(np.abs(v_j)) * np.sign(v_j)
            else:
                v_i_trans = v_i
                v_j_trans = v_j

        return np.linalg.norm(v_i_trans - v_j_trans)

    def _apply_distance_transform(self, D: np.ndarray) -> np.ndarray:
        """Apply distance transformation to distance matrix."""
        if self.distance_transform == 'sqrt':
            return np.sqrt(np.maximum(D, 0))
        elif self.distance_transform == 'log1p':
            return np.log1p(D)
        else:
            return D

    def _landmark_mds(self, D_landmarks: np.ndarray) -> np.ndarray:
        """
        Perform analytical classical MDS on landmark distance matrix.

        This method uses eigendecomposition of the double-centered
        inner product matrix, with enhanced numerical stability.

        Parameters
        ----------
        D_landmarks : np.ndarray
            Distance matrix between landmarks (already transformed).

        Returns
        -------
        Y_landmarks : np.ndarray
            Landmark embedding coordinates.
        """
        n = D_landmarks.shape[0]

        # Double centering to get inner product matrix
        J = np.eye(n) - np.ones((n, n)) / n
        B = -0.5 * J @ (D_landmarks ** 2) @ J

        # Force symmetrization for numerical stability
        B = (B + B.T) / 2

        # Eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(B)

        # Sort by eigenvalue (descending)
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        # Take top d positive eigenvalues
        d = self.embedding_dim
        eigvals = np.maximum(eigvals[:d], 0)

        # Check for degenerate case
        if np.sum(eigvals > 1e-10) < d:
            n_positive = np.sum(eigvals > 1e-10)
            warnings.warn(
                f"Only {n_positive} positive eigenvalues found, "
                f"requested embedding_dim={d}. "
                f"Result may have reduced dimensionality."
            )

        # Store for Nyström extension
        self._D_landmarks_sq = D_landmarks ** 2
        self._eigvals_mds = eigvals
        self._eigvecs_mds = eigvecs[:, :d]

        # Compute landmark embedding
        sqrt_eigvals = np.sqrt(eigvals)
        Y_landmarks = self._eigvecs_mds @ np.diag(sqrt_eigvals)

        return Y_landmarks

    def _nystrom_extension(self, D_all_to_landmarks: np.ndarray) -> np.ndarray:
        """
        Extend landmark embedding to all cells using Nyström extension formula.

        The Nyström extension computes the embedding for new points based on
        the eigendecomposition of the landmark points:

        y_i = b_i^T @ U @ Λ^{-1/2}

        where:
        - b_i = -0.5 * (δ_i - δ̄) is the centered inner product vector
        - δ_i is the squared distance vector from point i to all landmarks
        - δ̄ is the column mean of the landmark squared distance matrix
        - U is the eigenvector matrix from MDS
        - Λ is the eigenvalue diagonal matrix from MDS

        Parameters
        ----------
        D_all_to_landmarks : np.ndarray
            Distance matrix from all cells to landmarks (already transformed).

        Returns
        -------
        embedding : np.ndarray
            Embedding coordinates for all cells.
        """
        n_cells = D_all_to_landmarks.shape[0]

        # Squared distances from all points to landmarks
        delta_i = D_all_to_landmarks ** 2  # shape: (n_cells, n_landmarks)

        # Column mean of landmark squared distance matrix
        delta_bar = np.mean(self._D_landmarks_sq, axis=0)  # shape: (n_landmarks,)

        # Centered inner product vectors
        b_all = -0.5 * (delta_i - delta_bar)  # shape: (n_cells, n_landmarks)

        # Inverse sqrt of eigenvalues (with numerical stability)
        eps = 1e-12
        inv_sqrt_eigvals = 1.0 / (np.sqrt(self._eigvals_mds) + eps)

        # Nyström extension: y_i = b_i @ U @ diag(1/sqrt(Λ))
        embedding = b_all @ self._eigvecs_mds @ np.diag(inv_sqrt_eigvals)

        return embedding
