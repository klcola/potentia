"""
Hybrid computing architecture for Potentia.

This module provides the main orchestrator that coordinates all three stages
of the Potentia algorithm.
"""

import numpy as np
import scipy.sparse as sp
import psutil
from typing import Dict, Any, Optional, Literal
import warnings


class MemoryManager:
    """Manage memory usage for large datasets."""

    @staticmethod
    def check_memory_requirements(n_cells: int, n_features: int) -> Dict[str, float]:
        """
        Estimate memory requirements for Potentia analysis.

        Parameters
        ----------
        n_cells : int
            Number of cells.
        n_features : int
            Number of features (PCA dimensions).

        Returns
        -------
        mem_info : dict
            Memory information dictionary.
        """
        # Basic estimation for sparse kNN matrix
        nnz_estimate = n_cells * 30  # Approximate neighbors per cell
        mem_estimate = (nnz_estimate * 12) / (1024**3)  # GB (float64 + int32 indices)

        available_mem = psutil.virtual_memory().available / (1024**3)

        return {
            'estimated_memory_gb': mem_estimate,
            'available_memory_gb': available_mem,
            'feasible': mem_estimate < available_mem * 0.5,
            'n_cells': n_cells,
            'n_features': n_features,
        }


class HybridPotentia:
    """
    Main orchestrator for Potentia algorithm.

    This class implements the three-stage Potentia algorithm:
    1. Stage 1: Multi-scale topological graph construction
    2. Stage 2: Spectral dynamics information extraction
    3. Stage 3: Predictive potential distance embedding

    Parameters
    ----------
    use_gpu : bool, default=True
        Whether to use GPU acceleration for kNN search.
    n_neighbors : int, default=30
        Number of neighbors for graph construction.
    n_landmarks : int, default=5000
        Number of landmarks for Landmark MDS.
    embedding_dim : int, default=2
        Dimension of output embedding.
    diffusion_time : int, default=10
        Time horizon for predictive filtering.
    n_slow_features : int, default=10
        Number of slow features to extract.
    n_spectral_features : int, default=21
        Total spectral features to compute.
    embedding_method : {'original', 'proj_mds', 'proj_kernel'}, default='proj_mds'
        Stage 3 embedding method to use.
    kernel_mode : {'angular', 'projective'}, default='angular'
        Kernel mode for proj_kernel embedding method:
        - 'angular': based on direction cosine only (|u_i·u_j|)
        - 'projective': based on full projective distance (includes radial)
    kernel_sigma : float, default=0.5
        Bandwidth parameter for projective kernel.
    radial_mode : {'log', 'raw', 'log_squared'}, default='log'
        Radial coordinate mode for proj_kernel embedding:
        - 'log': use ρ = log(r + ε) (logarithmic radial)
        - 'raw': use raw radial magnitude r
        - 'log_squared': use (ρ)² (square of logarithmic radial)
    radial_scale : float, default=1.0
        Scaling factor applied to the radial coordinate.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(
        self,
        use_gpu: bool = True,
        n_neighbors: int = 30,
        n_landmarks: int = 5000,
        embedding_dim: int = 2,
        diffusion_time: int = 10,
        n_slow_features: int = 10,
        n_spectral_features: int = 21,
        embedding_method: Literal['original', 'proj_mds', 'proj_kernel'] = 'proj_mds',
        kernel_mode: Literal['angular', 'projective'] = 'angular',
        kernel_sigma: float = 0.5,
        radial_mode: Literal['log', 'raw', 'log_squared'] = 'log',
        radial_scale: float = 1.0,
        random_state: int = 42
    ):
        self.use_gpu = use_gpu
        self.n_neighbors = n_neighbors
        self.n_landmarks = n_landmarks
        self.embedding_dim = embedding_dim
        self.diffusion_time = diffusion_time
        self.n_slow_features = n_slow_features
        self.n_spectral_features = n_spectral_features
        self.embedding_method = embedding_method
        self.kernel_mode = kernel_mode
        self.kernel_sigma = kernel_sigma
        self.radial_mode = radial_mode
        self.radial_scale = radial_scale
        self.random_state = random_state

        # Stage instances (initialized lazily)
        self._stage1 = None
        self._stage2 = None
        self._stage3 = None

    def run(self, X: np.ndarray, **params) -> Dict[str, Any]:
        """
        Run complete Potentia pipeline.

        Parameters
        ----------
        X : np.ndarray
            Input data matrix (cells x features), typically PCA coordinates.
        **params : dict
            Override parameters:
            - n_neighbors: int
            - n_slow_features: int
            - n_spectral_features: int
            - embedding_method: str

        Returns
        -------
        results : dict
            Dictionary containing:
            - embedding: np.ndarray, low-dimensional embedding
            - spectral_results: dict, spectral decomposition results
            - graph_info: dict, graph construction information
            - params: dict, parameters used
        """
        # Override parameters
        n_neighbors = params.get('n_neighbors', self.n_neighbors)
        n_slow_features = params.get('n_slow_features', self.n_slow_features)
        n_spectral_features = params.get('n_spectral_features', self.n_spectral_features)
        embedding_method = params.get('embedding_method', self.embedding_method)

        print("=" * 50)
        print("Starting Potentia Algorithm")
        print("=" * 50)
        print(f"Input: {X.shape[0]} cells, {X.shape[1]} features")
        print(f"Parameters: n_neighbors={n_neighbors}, n_slow_features={n_slow_features}")
        print(f"Embedding method: {embedding_method}")
        print()

        # Check memory
        mem_info = MemoryManager.check_memory_requirements(X.shape[0], X.shape[1])
        if not mem_info['feasible']:
            warnings.warn(
                f"Memory may be insufficient. Estimated: {mem_info['estimated_memory_gb']:.2f} GB, "
                f"Available: {mem_info['available_memory_gb']:.2f} GB"
            )

        # Stage 1: Graph construction
        print("-" * 50)
        print("Stage 1: Multi-scale Topological Graph Construction")
        print("-" * 50)

        from .stage1_graph import GraphBuilder
        self._stage1 = GraphBuilder(
            n_neighbors=n_neighbors,
            use_gpu=self.use_gpu,
            random_state=self.random_state
        )
        P, distances, indices = self._stage1.build_diffusion_operator(X)

        # Validate Stage 1
        validation = self._stage1.validate_graph_construction(P, X.shape[0])
        if validation['row_stochastic_error'] > 1e-6:
            warnings.warn(f"Stage 1 validation warning: row stochastic error = {validation['row_stochastic_error']:.2e}")

        # Stage 2: Spectral decomposition
        print()
        print("-" * 50)
        print("Stage 2: Spectral Dynamics Information Extraction")
        print("-" * 50)

        from .stage2_spectral import SpectralDynamicsExtractor
        self._stage2 = SpectralDynamicsExtractor(
            n_slow_features=n_slow_features,
            n_spectral_decomposition_features=n_spectral_features,
            random_state=self.random_state
        )
        spectral_results = self._stage2.extract_spectral_dynamics(P, X)

        # Stage 3: Embedding
        print()
        print("-" * 50)
        print(f"Stage 3: Embedding ({embedding_method})")
        print("-" * 50)

        from .stage3 import get_embedding_method
        self._stage3 = get_embedding_method(
            embedding_method,
            embedding_dim=self.embedding_dim,
            diffusion_time=self.diffusion_time,
            n_landmarks=self.n_landmarks,
            random_state=self.random_state,
            kernel_mode=self.kernel_mode,
            kernel_sigma=self.kernel_sigma,
            radial_mode=self.radial_mode,
            radial_scale=self.radial_scale
        )
        embedding = self._stage3.compute_embedding(spectral_results)

        # Package results
        results = {
            'embedding': embedding,
            'spectral_results': spectral_results,
            'graph_info': {
                'P': P,
                'distances': distances,
                'indices': indices,
                'rho': self._stage1.rho_,
                'sigmas': self._stage1.sigmas_,
            },
            'params': {
                'n_neighbors': n_neighbors,
                'n_slow_features': n_slow_features,
                'n_spectral_features': n_spectral_features,
                'diffusion_time': self.diffusion_time,
                'n_landmarks': self.n_landmarks,
                'embedding_method': embedding_method,
                'kernel_mode': self.kernel_mode,
                'kernel_sigma': self.kernel_sigma,
                'radial_mode': self.radial_mode,
                'radial_scale': self.radial_scale,
            }
        }

        # Include u_pca if available (proj_kernel with angular mode)
        if hasattr(self._stage3, 'u_pca_') and self._stage3.u_pca_ is not None:
            results['u_pca'] = self._stage3.u_pca_

        print()
        print("=" * 50)
        print("Potentia Algorithm Completed Successfully")
        print("=" * 50)

        return results

    @property
    def stage1(self):
        """Return Stage 1 instance (GraphBuilder)."""
        return self._stage1

    @property
    def stage2(self):
        """Return Stage 2 instance (SpectralDynamicsExtractor)."""
        return self._stage2

    @property
    def stage3(self):
        """Return Stage 3 instance (Stage3Embedding)."""
        return self._stage3
