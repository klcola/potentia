"""
Projective Landmark MDS embedding.

This method uses left eigenvectors and the projective distance
defined in new_stage3.md, which properly handles opposite directions
in the eigenvector space.

Mathematical Foundation:
------------------------
For each cell i, define:
- η_i = (√λ_1^t ψ_1(i), ..., √λ_M^t ψ_M(i))  : weighted left eigenvector
- r_i = ||η_i||                                 : radial magnitude
- ρ_i = log(r_i + ε)                            : log radial coordinate
- u_i = η_i / r_i                               : unit direction vector

Projective distance:
D_proj(i,j) = min(||ρ_i u_i - ρ_j u_j||, ||ρ_i u_i + ρ_j u_j||)
            = √(ρ_i² + ρ_j² - 2ρ_i ρ_j |u_i · u_j|)

This distance satisfies:
- D_proj(i,j) = |ρ_i - ρ_j| when u_j = ±u_i (same/opposite direction)
- D_proj(i,j) = √(ρ_i² + ρ_j²) when u_i · u_j = 0 (orthogonal)
"""

import numpy as np
from typing import Dict
from sklearn.manifold import MDS
import warnings

from .base import Stage3Embedding


class ProjectiveMDS(Stage3Embedding):
    """
    Projective Landmark MDS embedding using left eigenvectors.

    This embedding method properly handles the sign ambiguity of eigenvectors
    by using a projective distance that identifies opposite directions.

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
    epsilon : float, default=1e-8
        Small constant for numerical stability.
    """

    def __init__(
        self,
        embedding_dim: int = 2,
        diffusion_time: int = 10,
        n_landmarks: int = 5000,
        random_state: int = 42,
        epsilon: float = 1e-8
    ):
        super().__init__(embedding_dim, diffusion_time, n_landmarks, random_state)
        self.epsilon = epsilon

        # Computed quantities
        self.eta_: np.ndarray = None  # Weighted left eigenvectors
        self.rho_: np.ndarray = None  # Log radial coordinates
        self.u_: np.ndarray = None    # Unit direction vectors

    def compute_embedding(self, spectral_results: Dict) -> np.ndarray:
        """
        Compute embedding using projective MDS.

        Parameters
        ----------
        spectral_results : dict
            Spectral results from Stage 2.

        Returns
        -------
        embedding : np.ndarray
            Low-dimensional embedding.
        """
        n_cells = spectral_results['eigvecs_left'].shape[0]
        n_slow = spectral_results['n_slow_features']

        # Use LEFT eigenvectors (key difference from original)
        eigvecs_left = spectral_results['eigvecs_left'][:, 1:n_slow + 1]
        eigvals = spectral_results['eigvals'][1:n_slow + 1]

        # Step 1: Compute weighted left eigenvector representation
        print("Stage 3 (proj_mds): Computing weighted left eigenvectors...")
        self._compute_eta_representation(eigvecs_left, eigvals)

        # Step 2: Compute spectral importance
        print("Stage 3 (proj_mds): Computing spectral importance...")
        self.spectral_importance_ = self._compute_spectral_importance(eigvals, eigvecs_left)

        # Step 3: Select landmarks
        print("Stage 3 (proj_mds): Selecting landmarks...")
        self.landmarks_ = self._select_landmarks(eigvecs_left, self.spectral_importance_)

        # Step 4: Compute projective distances between landmarks
        print("Stage 3 (proj_mds): Computing projective distances...")
        D_landmarks = self._compute_projective_distances()

        # Step 5: MDS on landmarks
        print("Stage 3 (proj_mds): Running MDS on landmarks...")
        Y_landmarks = self._landmark_mds(D_landmarks)

        # Step 6: Nyström extension
        print("Stage 3 (proj_mds): Extending to all cells...")
        embedding = self._nystrom_extension(Y_landmarks, D_landmarks)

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
        # Compute weights: λ_k^t
        weights = eigvals ** self.diffusion_time

        # η_i = (√w_1 ψ_1(i), ..., √w_M ψ_M(i))
        self.eta_ = eigvecs_left * np.sqrt(weights)

        # Radial magnitude: r_i = ||η_i||
        r = np.linalg.norm(self.eta_, axis=1)

        # Log radial coordinate: ρ_i = log(r_i + ε)
        self.rho_ = np.log(r + self.epsilon)

        # Unit direction: u_i = η_i / r_i
        r_safe = np.maximum(r, self.epsilon)
        self.u_ = self.eta_ / r_safe[:, np.newaxis]

    def _compute_projective_distances(self) -> np.ndarray:
        """
        Compute projective distances between landmarks.

        D_proj(i,j) = √(ρ_i² + ρ_j² - 2ρ_i ρ_j |u_i · u_j|)
        """
        n_landmarks = len(self.landmarks_)
        D = np.zeros((n_landmarks, n_landmarks))

        rho_l = self.rho_[self.landmarks_]
        u_l = self.u_[self.landmarks_]

        for i in range(n_landmarks):
            for j in range(i + 1, n_landmarks):
                rho_i, rho_j = rho_l[i], rho_l[j]
                u_i, u_j = u_l[i], u_l[j]

                # Projective distance
                dot_product = np.abs(np.dot(u_i, u_j))
                d_sq = rho_i**2 + rho_j**2 - 2 * rho_i * rho_j * dot_product
                d = np.sqrt(max(d_sq, 0))

                D[i, j] = d
                D[j, i] = d

        return D

    def _landmark_mds(self, D: np.ndarray) -> np.ndarray:
        """Perform classical MDS on landmark distance matrix."""
        n = D.shape[0]

        # Double centering
        J = np.eye(n) - np.ones((n, n)) / n
        B = -0.5 * J @ (D ** 2) @ J

        # Eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(B)

        # Sort descending
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        # Take positive eigenvalues only
        pos_mask = eigvals > 1e-10
        eigvals_pos = eigvals[pos_mask][:self.embedding_dim]
        eigvecs_pos = eigvecs[:, pos_mask][:, :self.embedding_dim]

        # Embedding
        L = np.diag(np.sqrt(eigvals_pos))
        Y = eigvecs_pos @ L

        return Y

    def _nystrom_extension(
        self,
        Y_landmarks: np.ndarray,
        D_landmarks: np.ndarray
    ) -> np.ndarray:
        """
        Extend landmark embedding to all cells using Nyström-like interpolation.
        """
        n_cells = self.rho_.shape[0]
        n_landmarks = len(self.landmarks_)

        # Compute projective distances from all cells to landmarks
        D_all = np.zeros((n_cells, n_landmarks))
        rho_l = self.rho_[self.landmarks_]
        u_l = self.u_[self.landmarks_]

        for i in range(n_cells):
            rho_i = self.rho_[i]
            u_i = self.u_[i]

            for j in range(n_landmarks):
                rho_j = rho_l[j]
                u_j = u_l[j]

                dot_product = np.abs(np.dot(u_i, u_j))
                d_sq = rho_i**2 + rho_j**2 - 2 * rho_i * rho_j * dot_product
                D_all[i, j] = np.sqrt(max(d_sq, 0))

        # Weighted interpolation
        weights = 1.0 / (D_all + self.epsilon)
        weights = weights / np.sum(weights, axis=1, keepdims=True)

        embedding = weights @ Y_landmarks

        return embedding
