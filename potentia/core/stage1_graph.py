"""
Stage 1: Multi-scale topological graph construction for Potentia algorithm.

This module implements the adaptive k-nearest neighbor graph construction
with local density normalization to build a robust diffusion operator.

Mathematical Foundation (from design/core.md):
=============================================

Step 1: Adaptive local distance normalization
---------------------------------------------
For each cell i:
1. Find k nearest neighbors: N(i)
2. ρ_i = distance to k-th nearest neighbor (local density indicator)
3. σ_i = adaptive bandwidth, solved from:
   Σ_{j∈N(i)} exp(-(d_ij - ρ_i) / σ_i) = log₂(k)

Step 2: Construct fuzzy topological affinity matrix
----------------------------------------------------
A_ij = exp(-(d_ij - ρ_i) / σ_i)  if j ∈ N(i)
A_ij = 0                          otherwise

Step 3: Symmetrize and build diffusion operator
-----------------------------------------------
S = (A + Aᵀ) / 2                    (symmetrized affinity)
D_ii = Σ_j S_ij                     (degree matrix)
P = D⁻¹ S                           (diffusion operator)

Properties of P:
- Row-stochastic: each row sums to 1
- P_ij represents transition probability in random walk
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import NearestNeighbors
from typing import Tuple, Dict, Any, Optional
import warnings


class GraphBuilder:
    """
    Builds adaptive multi-scale topological graph for Potentia algorithm.

    This class implements the first stage of Potentia, constructing a robust
    cell similarity graph that adapts to local density variations following
    the UMAP-inspired fuzzy topological approach.

    Parameters
    ----------
    n_neighbors : int, default=30
        Number of neighbors for kNN graph construction.
    metric : str, default='euclidean'
        Distance metric ('euclidean' or 'cosine').
    use_gpu : bool, default=True
        Whether to use GPU acceleration for kNN search.
    random_state : int, default=42
        Random seed for reproducibility.

    Attributes
    ----------
    rho_ : np.ndarray
        Distance to k-th nearest neighbor for each cell (local density).
    sigmas_ : np.ndarray
        Adaptive bandwidth parameters for each cell.
    S_ : scipy.sparse.csr_matrix
        Symmetric affinity matrix S (stored after build_diffusion_operator).
    P_ : scipy.sparse.csr_matrix
        Diffusion operator P (stored after build_diffusion_operator).
    """

    def __init__(
        self,
        n_neighbors: int = 30,
        metric: str = 'euclidean',
        use_gpu: bool = True,
        random_state: int = 42
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.use_gpu = use_gpu
        self.random_state = random_state

        # Attributes set after fitting
        self.rho_: Optional[np.ndarray] = None
        self.sigmas_: Optional[np.ndarray] = None
        self.distances_: Optional[np.ndarray] = None
        self.indices_: Optional[np.ndarray] = None
        self.S_: Optional[sp.csr_matrix] = None  # Symmetric affinity matrix
        self.P_: Optional[sp.csr_matrix] = None  # Diffusion operator

    def build_diffusion_operator(
        self,
        X: np.ndarray
    ) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
        """
        Build the diffusion operator through adaptive multi-scale graph construction.

        Parameters
        ----------
        X : np.ndarray, shape (n_cells, n_features)
            Input data matrix (typically PCA coordinates).

        Returns
        -------
        P : scipy.sparse.csr_matrix
            Diffusion operator (Markov transition matrix).
        distances : np.ndarray, shape (n_cells, n_neighbors)
            Distances to k-nearest neighbors.
        indices : np.ndarray, shape (n_cells, n_neighbors)
            Indices of k-nearest neighbors.
        """
        n_cells = X.shape[0]

        # Step 1: Compute k-nearest neighbors
        print("Stage 1: Computing k-nearest neighbors...")
        distances, indices = self._compute_knn(X)
        self.distances_ = distances
        self.indices_ = indices

        # Step 2: Compute local density (ρ_i = distance to k-th neighbor)
        self.rho_ = distances[:, -1].copy()

        # Step 3: Solve for adaptive bandwidth σ_i
        print("Stage 1: Solving adaptive bandwidth parameters...")
        self.sigmas_ = self._solve_sigmas(distances, self.rho_)

        # Step 4: Construct fuzzy topological affinity matrix
        print("Stage 1: Constructing affinity matrix...")
        A = self._construct_affinity_matrix(distances, indices, self.rho_, self.sigmas_, n_cells)

        # Step 5: Symmetrize and build diffusion operator
        print("Stage 1: Building diffusion operator...")
        S, P = self._build_diffusion_operator(A, n_cells)
        
        # Store S and P as instance attributes
        self.S_ = S
        self.P_ = P

        return P, distances, indices

    def _compute_knn(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute k-nearest neighbors."""
        if self.use_gpu:
            return self._compute_knn_faiss(X)
        else:
            return self._compute_knn_sklearn(X)

    def _compute_knn_faiss(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute kNN using Faiss with GPU support."""
        try:
            import faiss
        except ImportError:
            warnings.warn("Faiss not available, falling back to scikit-learn")
            self.use_gpu = False
            return self._compute_knn_sklearn(X)

        n_cells, n_features = X.shape

        # Convert to float32 for Faiss
        X_f32 = np.ascontiguousarray(X.astype(np.float32))

        # Create index based on metric
        if self.metric == 'euclidean':
            index = faiss.IndexFlatL2(n_features)
        elif self.metric == 'cosine':
            # Normalize for cosine similarity
            norms = np.linalg.norm(X_f32, axis=1, keepdims=True)
            X_f32 = X_f32 / np.maximum(norms, 1e-8)
            index = faiss.IndexFlatIP(n_features)  # Inner product for normalized vectors
        else:
            raise ValueError(f"Unsupported metric for Faiss: {self.metric}")

        # Move to GPU if available and requested
        if self.use_gpu:
            try:
                if hasattr(faiss, 'StandardGpuResources'):
                    res = faiss.StandardGpuResources()
                    index = faiss.index_cpu_to_gpu(res, 0, index)
            except Exception as e:
                warnings.warn(f"GPU initialization failed: {e}, using CPU")
                # Recreate index on CPU
                if self.metric == 'euclidean':
                    index = faiss.IndexFlatL2(n_features)
                else:
                    index = faiss.IndexFlatIP(n_features)

        # Add data and search
        index.add(X_f32)

        # Search for k+1 neighbors (including self)
        k_search = self.n_neighbors + 1
        distances, indices = index.search(X_f32, k_search)

        # Remove self (first neighbor)
        distances = distances[:, 1:]
        indices = indices[:, 1:]

        # For cosine similarity, convert to distance
        if self.metric == 'cosine':
            distances = 1 - distances

        return distances.astype(np.float64), indices

    def _compute_knn_sklearn(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute kNN using scikit-learn (CPU fallback)."""
        nn = NearestNeighbors(
            n_neighbors=self.n_neighbors + 1,  # Include self
            metric=self.metric,
            algorithm='auto'
        )
        nn.fit(X)
        distances, indices = nn.kneighbors(X)

        # Remove self
        distances = distances[:, 1:]
        indices = indices[:, 1:]

        return distances, indices

    def _solve_sigmas(
        self,
        distances: np.ndarray,
        rho: np.ndarray
    ) -> np.ndarray:
        """
        Solve for local bandwidth parameters σ_i using binary search.

        For each cell i, solve:
            Σ_{j∈N(i)} exp(-(d_ij - ρ_i) / σ_i) = log₂(k)

        Parameters
        ----------
        distances : np.ndarray, shape (n_cells, n_neighbors)
            Distances to k-nearest neighbors.
        rho : np.ndarray, shape (n_cells,)
            Distance to k-th nearest neighbor for each cell.

        Returns
        -------
        sigmas : np.ndarray, shape (n_cells,)
            Solved bandwidth parameters.
        """
        n_cells = distances.shape[0]
        sigmas = np.zeros(n_cells)

        # Target sum: log₂(k)
        target = np.log2(self.n_neighbors)

        for i in range(n_cells):
            sigmas[i] = self._binary_search_sigma(distances[i], rho[i], target)

        return sigmas

    def _binary_search_sigma(
        self,
        dist_row: np.ndarray,
        rho_i: float,
        target: float,
        tol: float = 1e-6,
        max_iter: int = 64
    ) -> float:
        """
        Binary search to solve for σ_i for a single cell.

        The equation: Σ_j exp(-(d_ij - ρ_i) / σ_i) = log₂(k)

        Following UMAP convention, we consider all neighbors and their distances
        relative to the k-th nearest neighbor distance (ρ_i). The sum should
        equal log₂(k) which is between 0 and k for k >= 1.

        Parameters
        ----------
        dist_row : np.ndarray
            Distances to k-nearest neighbors for one cell.
        rho_i : float
            Distance to k-th nearest neighbor.
        target : float
            Target affinity sum (log₂(k)).
        tol : float
            Tolerance for convergence.
        max_iter : int
            Maximum iterations.

        Returns
        -------
        sigma : float
            Solved bandwidth parameter.
        """
        # For numerical stability, work with relative distances
        # Subtract rho_i so that the k-th neighbor has distance 0
        relative_dists = dist_row - rho_i

        low, high = 1e-5, 1e3

        for _ in range(max_iter):
            sigma = (low + high) / 2

            # Compute normalized distances
            d_norm = relative_dists / sigma

            # Compute affinity sum
            # For d < rho, d_norm < 0, so exp(-d_norm) > 1
            # For d > rho, d_norm > 0, so exp(-d_norm) < 1
            # For d = rho, d_norm = 0, so exp(0) = 1

            # Clamp for numerical stability
            d_norm_clamped = np.clip(-d_norm, -700, 700)
            affinity_sum = np.exp(d_norm_clamped).sum()

            if not np.isfinite(affinity_sum) or affinity_sum > 1e100:
                # Overflow or too large, need larger sigma
                low = sigma
                continue

            if np.abs(affinity_sum - target) < tol:
                break

            if affinity_sum > target:
                # Need larger sigma to reduce affinities
                low = sigma
            else:
                # Need smaller sigma to increase affinities
                high = sigma

        # Return final sigma (clamped to reasonable range)
        return np.clip(sigma, 1e-3, 1e3)

    def _construct_affinity_matrix(
        self,
        distances: np.ndarray,
        indices: np.ndarray,
        rho: np.ndarray,
        sigmas: np.ndarray,
        n_cells: int
    ) -> sp.csr_matrix:
        """
        Construct the fuzzy topological affinity matrix A.

        A_ij = exp(-(d_ij - ρ_i) / σ_i)  if j ∈ N(i)
        A_ij = 0                          otherwise

        Parameters
        ----------
        distances : np.ndarray, shape (n_cells, n_neighbors)
        indices : np.ndarray, shape (n_cells, n_neighbors)
        rho : np.ndarray, shape (n_cells,)
        sigmas : np.ndarray, shape (n_cells,)
        n_cells : int

        Returns
        -------
        A : scipy.sparse.csr_matrix
            Affinity matrix (non-symmetric).
        """
        # Build sparse matrix from COO format
        row_indices = np.repeat(np.arange(n_cells), self.n_neighbors)
        col_indices = indices.flatten()

        # Compute affinities: exp(-(d_ij - ρ_i) / σ_i)
        d_norm = np.zeros_like(distances.flatten())
        for i in range(n_cells):
            start = i * self.n_neighbors
            end = start + self.n_neighbors
            d_norm[start:end] = (distances[i] - rho[i]) / sigmas[i]

        # Compute affinities with numerical stability
        # Clamp exponent values to avoid overflow
        d_norm_clamped = np.clip(-d_norm, -700, 700)
        affinities = np.exp(d_norm_clamped)

        # Create sparse matrix
        A = sp.csr_matrix(
            (affinities, (row_indices, col_indices)),
            shape=(n_cells, n_cells)
        )

        return A

    def _build_diffusion_operator(
        self,
        A: sp.csr_matrix,
        n_cells: int
    ) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
        """
        Build diffusion operator P = D⁻¹S from affinity matrix A.

        Steps:
        1. Symmetrize: S = (A + Aᵀ) / 2
        2. Compute degree matrix: D_ii = Σ_j S_ij
        3. Normalize: P = D⁻¹ S

        Parameters
        ----------
        A : scipy.sparse.csr_matrix
            Affinity matrix.
        n_cells : int
            Number of cells.

        Returns
        -------
        S : scipy.sparse.csr_matrix
            Symmetric affinity matrix.
        P : scipy.sparse.csr_matrix
            Diffusion operator (row-stochastic).
        """
        # Symmetrize: S = (A + Aᵀ) / 2
        S = (A + A.T) / 2

        # Compute degree matrix
        degrees = np.array(S.sum(axis=1)).flatten()

        # Handle isolated nodes
        degrees = np.maximum(degrees, 1e-12)

        # Build inverse degree matrix
        D_inv = sp.diags(1.0 / degrees)

        # Diffusion operator: P = D⁻¹ S
        P = D_inv @ S

        return S.tocsr(), P.tocsr()

    def validate_graph_construction(
        self,
        P: sp.csr_matrix,
        n_cells: int
    ) -> Dict[str, Any]:
        """
        Validate the constructed diffusion operator.

        Parameters
        ----------
        P : scipy.sparse.csr_matrix
            Diffusion operator to validate.
        n_cells : int
            Number of cells.

        Returns
        -------
        validation_metrics : dict
            Dictionary containing validation metrics.
        """
        metrics = {}

        # Check row-stochasticity (each row sums to 1)
        row_sums = np.array(P.sum(axis=1)).flatten()
        metrics['row_stochastic_error'] = np.max(np.abs(row_sums - 1.0))
        metrics['is_row_stochastic'] = metrics['row_stochastic_error'] < 1e-8

        # Check sparsity
        metrics['sparsity'] = 1.0 - P.nnz / (n_cells * n_cells)
        metrics['nnz_per_row'] = P.nnz / n_cells

        # Check for isolated nodes
        metrics['isolated_nodes'] = np.sum(row_sums < 1e-10)

        # Check eigenvalue properties (largest should be 1)
        try:
            eigvals = eigsh(P.astype(np.float64), k=2, which='LM', return_eigenvectors=False)
            eigvals = np.sort(eigvals)[::-1]
            metrics['largest_eigenvalue'] = eigvals[0]
            metrics['second_eigenvalue'] = eigvals[1] if len(eigvals) > 1 else None
            metrics['spectral_gap'] = eigvals[0] - eigvals[1] if len(eigvals) > 1 else None
        except Exception as e:
            warnings.warn(f"Eigenvalue computation failed: {e}")
            metrics['largest_eigenvalue'] = None

        # Validate σ values
        if self.sigmas_ is not None:
            metrics['sigma_mean'] = np.mean(self.sigmas_)
            metrics['sigma_std'] = np.std(self.sigmas_)
            metrics['sigma_min'] = np.min(self.sigmas_)
            metrics['sigma_max'] = np.max(self.sigmas_)

        return metrics

    def get_affinity_matrix(self) -> Optional[sp.csr_matrix]:
        """
        Get the symmetric affinity matrix S.

        Returns
        -------
        S : scipy.sparse.csr_matrix or None
            Symmetric affinity matrix S. Returns None if build_diffusion_operator
            has not been called yet.

        Notes
        -----
        The affinity matrix S is computed as:
        S = (A + A^T) / 2

        where A is the fuzzy topological affinity matrix before symmetrization.
        The diffusion operator is then: P = D^{-1} S
        """
        return self.S_

    def get_diffusion_operator(self) -> Optional[sp.csr_matrix]:
        """
        Get the diffusion operator P.

        Returns
        -------
        P : scipy.sparse.csr_matrix or None
            Diffusion operator P = D^{-1}S. Returns None if build_diffusion_operator
            has not been called yet.
        """
        return self.P_

    def get_graph_info(self) -> Dict[str, Any]:
        """
        Get information about the constructed graph.

        Returns
        -------
        info : dict
            Dictionary containing graph information.
        """
        return {
            'n_neighbors': self.n_neighbors,
            'metric': self.metric,
            'use_gpu': self.use_gpu,
            'rho': self.rho_,
            'sigmas': self.sigmas_,
        }


def build_diffusion_operator(
    X: np.ndarray,
    n_neighbors: int = 30,
    metric: str = 'euclidean',
    use_gpu: bool = True,
    random_state: int = 42
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """
    Convenience function to build diffusion operator.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_features)
        Input data matrix.
    n_neighbors : int, default=30
        Number of neighbors for kNN graph.
    metric : str, default='euclidean'
        Distance metric.
    use_gpu : bool, default=True
        Whether to use GPU acceleration.
    random_state : int, default=42
        Random seed.

    Returns
    -------
    P : scipy.sparse.csr_matrix
        Diffusion operator.
    distances : np.ndarray
        Distances to k-nearest neighbors.
    indices : np.ndarray
        Indices of k-nearest neighbors.
    """
    builder = GraphBuilder(
        n_neighbors=n_neighbors,
        metric=metric,
        use_gpu=use_gpu,
        random_state=random_state
    )
    return builder.build_diffusion_operator(X)
