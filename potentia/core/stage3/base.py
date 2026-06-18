"""
Base class for Stage 3 embedding methods.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Optional
from sklearn.cluster import MiniBatchKMeans


class Stage3Embedding(ABC):
    """
    Abstract base class for Stage 3 embedding methods.

    All embedding methods must implement the compute_embedding method
    that takes spectral results from Stage 2 and returns a low-dimensional
    embedding.
    """

    def __init__(
        self,
        embedding_dim: int = 2,
        diffusion_time: int = 10,
        n_landmarks: int = 5000,
        random_state: int = 42
    ):
        """
        Initialize embedding method.

        Parameters
        ----------
        embedding_dim : int, default=2
            Dimension of output embedding.
        diffusion_time : int, default=10
            Time horizon for predictive filtering (t in weight function).
        n_landmarks : int, default=5000
            Number of landmarks for scalable embedding.
        random_state : int, default=42
            Random seed for reproducibility.
        """
        self.embedding_dim = embedding_dim
        self.diffusion_time = diffusion_time
        self.n_landmarks = n_landmarks
        self.random_state = random_state

        # Results
        self.landmarks_: Optional[np.ndarray] = None
        self.spectral_importance_: Optional[np.ndarray] = None

    @abstractmethod
    def compute_embedding(self, spectral_results: Dict) -> np.ndarray:
        """
        Compute low-dimensional embedding from spectral results.

        Parameters
        ----------
        spectral_results : dict
            Spectral dynamics results from Stage 2, containing:
            - eigvals: eigenvalues
            - eigvecs_right: right eigenvectors
            - eigvecs_left: left eigenvectors
            - pi: stationary distribution
            - U: potential landscape

        Returns
        -------
        embedding : np.ndarray, shape (n_cells, embedding_dim)
            Low-dimensional embedding coordinates.
        """
        pass

    def _compute_spectral_importance(
        self,
        eigvals: np.ndarray,
        eigvecs: np.ndarray
    ) -> np.ndarray:
        """
        Compute spectral importance scores for each cell.

        s_i = Σ_k [λ_k / (1 - λ_k)] × ψ_k(i)²

        This measures how "extreme" a cell is in the slow mode space,
        useful for landmark selection.

        Parameters
        ----------
        eigvals : np.ndarray
            Eigenvalues (λ_k).
        eigvecs : np.ndarray
            Eigenvectors (ψ_k as columns).

        Returns
        -------
        importance : np.ndarray
            Spectral importance scores.
        """
        n_cells = eigvecs.shape[0]
        importance = np.zeros(n_cells)

        for k, lambda_k in enumerate(eigvals):
            # Skip the trivial eigenvalue λ_0 = 1
            if k == 0:
                continue
            # Weight: λ_k / (1 - λ_k)
            weight = lambda_k / max(1 - lambda_k, 1e-10)
            importance += weight * (eigvecs[:, k] ** 2)

        return importance

    def _select_landmarks(
        self,
        eigvecs: np.ndarray,
        spectral_importance: np.ndarray
    ) -> np.ndarray:
        """
        Select landmarks using spectral importance-guided stratified sampling.

        Ensures landmarks cover the slow variable space well while
        oversampling dynamically important regions.

        Parameters
        ----------
        eigvecs : np.ndarray
            Slow variable coordinates (eigenvectors).
        spectral_importance : np.ndarray
            Spectral importance scores.

        Returns
        -------
        landmarks : np.ndarray
            Indices of selected landmark cells.
        """
        n_cells = eigvecs.shape[0]
        n_clusters = min(self.n_landmarks * 5, n_cells // 5, 500)

        # Cluster in slow variable space
        try:
            kmeans = MiniBatchKMeans(
                n_clusters=n_clusters,
                random_state=self.random_state,
                batch_size=min(1000, n_cells),
                n_init=3
            )
            labels = kmeans.fit_predict(eigvecs)
        except Exception:
            # Fallback to random sampling
            return np.random.choice(n_cells, size=min(self.n_landmarks, n_cells), replace=False)

        # Stratified sampling from each cluster
        landmarks = []
        for cluster_id in range(n_clusters):
            cluster_indices = np.where(labels == cluster_id)[0]
            if len(cluster_indices) == 0:
                continue

            # Number of samples from this cluster
            n_samples = max(1, int(self.n_landmarks * len(cluster_indices) / n_cells))

            # Weight by spectral importance within cluster
            cluster_importance = spectral_importance[cluster_indices]
            if np.sum(cluster_importance) > 0:
                weights = cluster_importance / np.sum(cluster_importance)
            else:
                weights = np.ones(len(cluster_indices)) / len(cluster_indices)

            # Sample
            n_samples = min(n_samples, len(cluster_indices))
            sampled = np.random.choice(
                cluster_indices,
                size=n_samples,
                replace=False,
                p=weights
            )
            landmarks.extend(sampled)

        landmarks = np.array(landmarks)

        # Ensure we have exactly n_landmarks
        if len(landmarks) > self.n_landmarks:
            landmarks = landmarks[:self.n_landmarks]
        elif len(landmarks) < self.n_landmarks:
            additional = np.random.choice(
                n_cells,
                size=self.n_landmarks - len(landmarks),
                replace=False,
                p=spectral_importance / np.sum(spectral_importance)
            )
            landmarks = np.concatenate([landmarks, additional])

        return np.unique(landmarks)

    def get_landmarks(self) -> Optional[np.ndarray]:
        """Return indices of selected landmarks."""
        return self.landmarks_
