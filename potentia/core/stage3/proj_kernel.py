"""
Projective kernel spectral embedding.

This method uses a kernel-based approach to embed cells into a polar
coordinate system where:
- Radial coordinate: ρ = log(||η||) reflects dynamic intensity
- Angular coordinate: from spectral embedding of the projective kernel

Mathematical Foundation:
------------------------
1. Build projective similarity kernel:
   W_ij = exp(-(1 - |u_i · u_j|) / σ²)

   This kernel is insensitive to sign flips of eigenvectors.

2. Spectral embedding from kernel matrix (like diffusion maps).

3. Polar coordinate transformation:
   (x, y) = (ρ cos θ, ρ sin θ)

   This gives a "star" pattern where cells with similar directions
   (regardless of sign) are on the same ray.
"""

import numpy as np
from typing import Dict, Optional, Literal
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import PCA
import warnings

from .base import Stage3Embedding


class ProjectiveKernel(Stage3Embedding):
    """
    Projective kernel spectral embedding using left eigenvectors.

    This method creates a "star" visualization where:
    - Cells with similar identity (same direction in eigenvector space)
      lie on the same ray.
    - Radial distance reflects dynamic intensity (potential).

    Parameters
    ----------
    embedding_dim : int, default=2
        Output embedding dimension.
    diffusion_time : int, default=10
        Time horizon for predictive filtering.
    n_landmarks : int, default=5000
        Number of landmarks (used for large-scale approximation).
    random_state : int, default=42
        Random seed.
    kernel_sigma : float, default=0.5
        Bandwidth parameter for projective kernel.
    kernel_mode : {'angular', 'projective'}, default='angular'
        Type of kernel to use:
        - 'angular': based on direction cosine only (|u_i·u_j|)
        - 'projective': based on full projective distance (includes radial)
    radial_mode : {'log', 'raw', 'log_squared'}, default='log'
        Determines how the radial coordinate is computed in the final polar plot:
        - 'log': use ρ = log(r + ε) (logarithmic radial, good for compressing dynamic range)
        - 'raw': use the raw radial magnitude r (may cause extreme points to dominate the plot)
        - 'log_squared': use (ρ)², square of the logarithmic radial, further amplifies differences
    radial_scale : float, default=1.0
        Scaling factor applied to the radial coordinate after mode transformation.
    epsilon : float, default=1e-8
        Small constant for numerical stability.
    """

    def __init__(
        self,
        embedding_dim: int = 2,
        diffusion_time: int = 10,
        n_landmarks: int = 5000,
        random_state: int = 42,
        kernel_sigma: float = 0.5,
        kernel_mode: Literal['angular', 'projective'] = 'angular',
        radial_mode: Literal['log', 'raw', 'log_squared'] = 'log',
        radial_scale: float = 1.0,
        epsilon: float = 1e-8
    ):
        super().__init__(embedding_dim, diffusion_time, n_landmarks, random_state)
        self.kernel_sigma = kernel_sigma
        self.kernel_mode = kernel_mode
        self.radial_mode = radial_mode
        self.radial_scale = radial_scale
        self.epsilon = epsilon

        # Computed quantities
        self.eta_: np.ndarray = None
        self.r_: np.ndarray = None          # radial magnitude
        self.rho_: np.ndarray = None        # log radial
        self.u_: np.ndarray = None           # direction cosines
        self.theta_: np.ndarray = None       # angular coordinates (final)
        self.u_pca_: np.ndarray = None       # PCA of direction cosines (angular kernel_mode only)
        self.landmarks_: np.ndarray = None   # indices of landmarks (if used)

    def compute_embedding(self, spectral_results: Dict) -> np.ndarray:
        """
        Compute embedding using projective kernel method.

        Parameters
        ----------
        spectral_results : dict
            Spectral results from Stage 2.

        Returns
        -------
        embedding : np.ndarray
            Low-dimensional embedding in polar coordinates.
        """
        n_cells = spectral_results['eigvecs_left'].shape[0]
        n_slow = spectral_results['n_slow_features']

        # Use LEFT eigenvectors
        eigvecs_left = spectral_results['eigvecs_left'][:, 1:n_slow + 1]
        eigvals = spectral_results['eigvals'][1:n_slow + 1]

        # Step 1: Compute weighted left eigenvector representation
        print("Stage 3 (proj_kernel): Computing weighted left eigenvectors...")
        self._compute_eta_representation(eigvecs_left, eigvals)

        # Step 2: Build projective kernel
        print(f"Stage 3 (proj_kernel): Building {self.kernel_mode} kernel...")
        W = self._build_projective_kernel()

        # Step 3: Spectral embedding from kernel
        print("Stage 3 (proj_kernel): Computing spectral embedding...")
        angles = self._spectral_embedding_from_kernel(W)

        # Step 4: Convert to polar coordinates
        print("Stage 3 (proj_kernel): Converting to polar coordinates...")
        embedding = self._polar_coordinates(angles)

        return embedding

    def _compute_eta_representation(
        self,
        eigvecs_left: np.ndarray,
        eigvals: np.ndarray
    ):
        """
        Compute the weighted left eigenvector representation.

        η_i = (√λ_1^{2t} ψ_1(i), ..., √λ_M^{2t} ψ_M(i))
        r_i = ||η_i||
        ρ_i = log(r_i + ε)
        u_i = η_i / r_i
        """
        # Weights
        weights = eigvals ** self.diffusion_time

        # η
        self.eta_ = eigvecs_left * np.sqrt(weights)

        # Radial magnitude
        self.r_ = np.linalg.norm(self.eta_, axis=1)

        # Log radial
        self.rho_ = np.log(self.r_ + self.epsilon)

        # Unit direction (direction cosines)
        r_safe = np.maximum(self.r_, self.epsilon)
        self.u_ = self.eta_ / r_safe[:, np.newaxis]

        # PCA of direction cosines u (angular kernel_mode only)
        if self.kernel_mode == 'angular':
            print("Stage 3 (proj_kernel): Computing PCA of direction cosines u...")
            n_components = min(self.embedding_dim, self.u_.shape[1])
            pca = PCA(n_components=n_components, random_state=self.random_state)
            self.u_pca_ = pca.fit_transform(self.u_)
            print(f"  Explained variance ratio: {pca.explained_variance_ratio_}")
        else:
            self.u_pca_ = None

    def _build_projective_kernel(self) -> np.ndarray:
        """
        Build projective similarity kernel according to kernel_mode.
        """
        n_cells = self.u_.shape[0]

        # For large datasets, use landmarks to approximate
        if n_cells > self.n_landmarks:
            return self._build_landmark_kernel()

        # Compute pairwise kernel values
        W = np.zeros((n_cells, n_cells))
        chunk_size = 1000

        for i_start in range(0, n_cells, chunk_size):
            i_end = min(i_start + chunk_size, n_cells)
            u_chunk = self.u_[i_start:i_end]
            r_chunk = self.r_[i_start:i_end] if self.kernel_mode == 'projective' else None

            for j_start in range(0, n_cells, chunk_size):
                j_end = min(j_start + chunk_size, n_cells)
                u_j = self.u_[j_start:j_end]
                r_j = self.r_[j_start:j_end] if self.kernel_mode == 'projective' else None

                # Compute |u_i · u_j|
                dot_abs = np.abs(u_chunk @ u_j.T)

                if self.kernel_mode == 'angular':
                    # Angular kernel: exp(-(1 - |u·u|) / σ²)
                    W_chunk = np.exp(-(1 - dot_abs) / (self.kernel_sigma ** 2))

                elif self.kernel_mode == 'projective':
                    # Projective distance squared: r_i² + r_j² - 2 r_i r_j |u·u|
                    # We need to broadcast properly
                    r_i_sq = r_chunk[:, np.newaxis] ** 2   # shape (chunk_i, 1)
                    r_j_sq = r_j[np.newaxis, :] ** 2       # shape (1, chunk_j)
                    prod = r_chunk[:, np.newaxis] * r_j[np.newaxis, :]  # (chunk_i, chunk_j)
                    D2 = r_i_sq + r_j_sq - 2 * prod * dot_abs
                    W_chunk = np.exp(-D2 / (self.kernel_sigma ** 2))
                else:
                    raise ValueError(f"Unknown kernel_mode: {self.kernel_mode}")

                W[i_start:i_end, j_start:j_end] = W_chunk

        return W

    def _build_landmark_kernel(self) -> np.ndarray:
        """Build kernel for landmarks only (for large datasets)."""
        n_cells = self.u_.shape[0]

        # Simple random sampling for landmarks
        np.random.seed(self.random_state)
        landmarks = np.random.choice(n_cells, size=self.n_landmarks, replace=False)
        self.landmarks_ = landmarks

        # Compute kernel for landmarks
        u_l = self.u_[landmarks]
        if self.kernel_mode == 'projective':
            r_l = self.r_[landmarks]

        dot_abs = np.abs(u_l @ u_l.T)

        if self.kernel_mode == 'angular':
            W = np.exp(-(1 - dot_abs) / (self.kernel_sigma ** 2))
        else:  # projective
            # Compute r_i^2 + r_j^2 - 2 r_i r_j |u·u|
            r_i_sq = r_l[:, np.newaxis] ** 2
            r_j_sq = r_l[np.newaxis, :] ** 2
            prod = r_l[:, np.newaxis] * r_l[np.newaxis, :]
            D2 = r_i_sq + r_j_sq - 2 * prod * dot_abs
            W = np.exp(-D2 / (self.kernel_sigma ** 2))

        return W

    def _spectral_embedding_from_kernel(self, W: np.ndarray) -> np.ndarray:
        """
        Compute spectral embedding from kernel matrix.

        Use the first few non-trivial eigenvectors of the
        normalized graph Laplacian.
        """
        n = W.shape[0]

        # Compute degree matrix
        d = W.sum(axis=1)

        # Normalized Laplacian: L_sym = I - D^{-1/2} W D^{-1/2}
        d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, self.epsilon))
        D_inv_sqrt = np.diag(d_inv_sqrt)

        L_sym = np.eye(n) - D_inv_sqrt @ W @ D_inv_sqrt

        # Compute eigenvectors (smallest eigenvalues correspond to smooth functions)
        # The smallest is always 0 (constant eigenvector), skip it
        try:
            # Use scipy sparse eigensolver for efficiency
            L_sparse = csr_matrix(L_sym)
            eigvals, eigvecs = eigsh(
                L_sparse,
                k=self.embedding_dim + 1,
                which='SM',  # Smallest magnitude
                tol=1e-6
            )
        except Exception:
            # Fallback to dense
            eigvals, eigvecs = np.linalg.eigh(L_sym)
            eigvals = eigvals[:self.embedding_dim + 1]
            eigvecs = eigvecs[:, :self.embedding_dim + 1]

        # Sort by eigenvalue
        idx = np.argsort(eigvals)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        # Skip the first (constant) eigenvector
        embedding = eigvecs[:, 1:self.embedding_dim + 1]

        # Handle the case where we have landmarks
        if self.landmarks_ is not None and len(self.landmarks_) < self.u_.shape[0]:
            # Need to extend to all cells
            return self._extend_embedding(embedding)

        return embedding

    def _extend_embedding(self, landmark_embedding: np.ndarray) -> np.ndarray:
        """
        Extend landmark embedding to all cells.

        For non-landmark cells, the angular coordinates are interpolated
        using the direction cosine similarity |u_i·u_ℓ| as weights.
        This is a simple approximation that works reasonably for both kernel modes,
        because the radial information is added later via ρ in polar coordinates.
        For more accurate extension when using projective distance kernel,
        one could compute full similarities with landmarks, but this is omitted
        for computational efficiency.
        """
        n_cells = self.u_.shape[0]
        n_dims = landmark_embedding.shape[1]

        # For non-landmark cells, interpolate based on direction similarity
        embedding = np.zeros((n_cells, n_dims))

        for i in range(n_cells):
            # Find similar landmarks based on direction
            similarities = np.abs(self.u_[i] @ self.u_[self.landmarks_].T)

            # Soft assignment
            weights = similarities / np.sum(similarities)

            # Weighted combination
            embedding[i] = weights @ landmark_embedding

        return embedding

    def _polar_coordinates(self, angles: np.ndarray) -> np.ndarray:
        """
        Convert to polar coordinates.

        (x, y) = (radial * cos θ, radial * sin θ)

        The radial coordinate is chosen based on `radial_mode`:
        - 'log': ρ = log(r + ε)   (default)
        - 'raw': r (original radial magnitude)
        - 'log_squared': (ρ)² (square of logarithmic radial)
        """
        # Select radial coordinate based on mode
        if self.radial_mode == 'log':
            base_radial = self.rho_
        elif self.radial_mode == 'raw':
            base_radial = self.r_
        elif self.radial_mode == 'log_squared':
            base_radial = self.rho_ ** 2
        else:
            raise ValueError(f"Unknown radial_mode: {self.radial_mode}")

        # Apply scaling factor
        radial = base_radial * self.radial_scale

        # Get angle from embedding
        if angles.shape[1] >= 2:
            theta = np.arctan2(angles[:, 1], angles[:, 0])
        else:
            # If only 1D, use arccos
            theta = np.arccos(np.clip(angles[:, 0], -1, 1))

        self.theta_ = theta

        # Polar to Cartesian
        x = radial * np.cos(theta)
        y = radial * np.sin(theta)

        return np.column_stack([x, y])
