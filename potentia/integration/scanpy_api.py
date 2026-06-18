"""
Scanpy integration API for Potentia algorithm.

This module provides Scanpy-compatible functions for running Potentia
analysis and storing results in standard AnnData locations.
"""

import scanpy as sc
import numpy as np
from typing import Optional, Dict, Any
import warnings

from ..core.hybrid_compute import HybridPotentia


def potentia(adata,
             n_neighbors: int = 30,
             n_slow_features: int = 10,
             n_spectral_decomposition_features: int = 21,
             diffusion_time: int = 10,
             n_landmarks: int = 5000,
             embedding_method: str = 'proj_mds',
             kernel_mode: str = 'angular',
             kernel_sigma: float = 0.5,
             radial_mode: str = 'log',
             radial_scale: float = 1.0,
             use_gpu: bool = True,
             copy: bool = False,
             **kwargs) -> Optional[sc.AnnData]:
    """
    Run Potentia algorithm on AnnData object.

    This function implements the three-stage Potentia algorithm:
    1. Multi-scale topological graph construction
    2. Spectral dynamics information extraction
    3. Predictive potential distance embedding

    Parameters
    ----------
    adata : AnnData
        Annotated data object
    n_neighbors : int, default=30
        Number of neighbors for graph construction
    n_slow_features : int, default=10
        Number of slow features to extract
    n_spectral_decomposition_features : int, default=21
        Total number of spectral decomposition features to compute
        Fast features = n_spectral_decomposition_features - n_slow_features
    diffusion_time : int, default=10
        Diffusion time for information bottleneck
    n_landmarks : int, default=5000
        Number of landmarks for large-scale MDS
    embedding_method : {'original', 'proj_mds', 'proj_kernel'}, default='proj_mds'
        Stage 3 embedding method to use
    kernel_mode : {'angular', 'projective'}, default='angular'
        Kernel mode for proj_kernel embedding method:
        - 'angular': based on direction cosine only (|u_i·u_j|)
        - 'projective': based on full projective distance (includes radial)
    kernel_sigma : float, default=0.5
        Bandwidth parameter for projective kernel
    radial_mode : {'log', 'raw', 'log_squared'}, default='log'
        Radial coordinate mode for proj_kernel embedding:
        - 'log': use ρ = log(r + ε) (logarithmic radial)
        - 'raw': use raw radial magnitude r
        - 'log_squared': use (ρ)² (square of logarithmic radial)
    radial_scale : float, default=1.0
        Scaling factor applied to the radial coordinate
    use_gpu : bool, default=True
        Whether to use GPU acceleration
    copy : bool, default=False
        Return a copy instead of writing to adata

    Returns
    -------
    adata : AnnData or None
        Depending on `copy`, returns a copy or None
    """
    adata = adata.copy() if copy else adata

    # Validate input
    if 'X_pca' not in adata.obsm:
        raise ValueError("Please run PCA first: sc.pp.pca(adata)")

    X_pca = adata.obsm['X_pca']

    # Run Potentia algorithm
    print("Running Potentia algorithm...")
    potentia_runner = HybridPotentia(
        use_gpu=use_gpu,
        n_landmarks=n_landmarks,
        diffusion_time=diffusion_time,
        embedding_method=embedding_method,
        kernel_mode=kernel_mode,
        kernel_sigma=kernel_sigma,
        radial_mode=radial_mode,
        radial_scale=radial_scale
    )

    results = potentia_runner.run(
        X_pca,
        n_neighbors=n_neighbors,
        n_slow_features=n_slow_features,
        n_spectral_features=n_spectral_decomposition_features,
        embedding_method=embedding_method
    )

    # Store results in standard AnnData locations
    _store_potentia_results(adata, results)

    print("Potentia analysis completed successfully!")
    return adata if copy else None


def potentia_embedding(adata,
                      basis: str = 'potentia',
                      color: Optional[str] = None,
                      **kwargs) -> None:
    """Plot Potentia embedding."""
    return sc.pl.embedding(adata, basis=basis, color=color, **kwargs)


def get_pca_variance(adata) -> np.ndarray:
    """Get PCA variance explained."""
    if 'pca' not in adata.uns:
        raise ValueError("PCA not computed")
    return adata.uns['pca']['variance_ratio']


# Helper functions

def _store_potentia_results(adata, results: Dict[str, Any]) -> None:
    """Store Potentia results in standard AnnData locations."""

    # Store embedding
    adata.obsm['X_potentia'] = results['embedding']

    # Get spectral results
    spectral_results = results['spectral_results']
    graph_info = results.get('graph_info', {})

    # --- Store Stage 2 results ---

    # 1. Store scalar results in obs
    if 'U' in spectral_results:
        adata.obs['potential'] = spectral_results['U']
    if 'pi' in spectral_results:
        adata.obs['stationary'] = spectral_results['pi']

    # 2. Store eigenvectors in obsm
    if 'eigvecs_right' in spectral_results:
        phi_matrix = spectral_results['eigvecs_right']
        adata.obsm['eigvecs_right'] = phi_matrix
        adata.obsm['X_phi'] = phi_matrix  # Keep backward compatibility

        # Store slow features
        n_slow = spectral_results.get('n_slow_features', phi_matrix.shape[1])
        if n_slow > 0:
            slow_features = phi_matrix[:, 1:n_slow+1]  # Skip first eigenvector
            adata.obsm['X_slow'] = slow_features

        # Store fast features if available
        if phi_matrix.shape[1] > n_slow + 1:
            fast_features = phi_matrix[:, n_slow+1:]
            adata.obsm['X_fast'] = fast_features

    # 3. Store left eigenvectors
    if 'eigvecs_left' in spectral_results:
        psi_matrix = spectral_results['eigvecs_left']
        adata.obsm['eigvecs_left'] = psi_matrix
        adata.obsm['X_psi'] = psi_matrix  # Keep backward compatibility

    # 4. Store vector field in obsm
    # Convention: multi-dimensional data uses bare key (vector_field),
    #             2D reduced data uses X_ prefix (X_vector_field)
    b = spectral_results.get('b')
    if b is not None:
        # Ensure 2D (already processed in extractor, but be safe)
        if b.ndim == 1:
            b = b.reshape(-1, 1)
        adata.obsm['vector_field'] = b
    else:
        warnings.warn("Vector field not computed; adata.obsm['vector_field'] not set.")

    # --- Store Stage 1 results (for vector_field plugin) ---
    if 'potentia' not in adata.uns:
        adata.uns['potentia'] = {}

    adata.uns['potentia']['stage1'] = {
        'P': graph_info.get('P'),
        'indices': graph_info.get('indices'),
        'distances': graph_info.get('distances'),
        'rho': graph_info.get('rho'),
        'sigmas': graph_info.get('sigmas'),
        'n_neighbors': results.get('params', {}).get('n_neighbors', 30),
    }

    # --- Store Stage 2 complete results ---
    # Convert numpy arrays to lists for JSON serialization where needed
    stage2_results = {
        'eigvals': spectral_results['eigvals'].tolist() if hasattr(spectral_results['eigvals'], 'tolist') else list(spectral_results['eigvals']),
        'eigvecs_right': spectral_results['eigvecs_right'],
        'eigvecs_left': spectral_results['eigvecs_left'],
        'pi': spectral_results.get('pi'),
        'U': spectral_results.get('U'),
        'b': spectral_results.get('b'),
        'time_scales': spectral_results.get('time_scales', []),
        'validation_metrics': spectral_results.get('validation_metrics', {}),
        'n_slow_features': spectral_results.get('n_slow_features', 10),
        'n_spectral_decomposition_features': spectral_results.get('n_spectral_decomposition_features', 21),
    }
    adata.uns['potentia']['stage2'] = stage2_results

    # --- Store parameters ---
    adata.uns['potentia']['params'] = results.get('params', {})

    # --- Store u_pca if available (proj_kernel with angular mode) ---
    u_pca = results.get('u_pca')
    if u_pca is not None:
        adata.obsm['X_u_pca'] = u_pca


# Monkey patch for Scanpy compatibility

def _patch_scanpy():
    """Patch Scanpy to include Potentia functions."""
    try:
        import scanpy as sc

        # Add to sc.tl (tools)
        sc.tl.potentia = potentia

        # Add to sc.pl (plotting)
        sc.pl.potentia_embedding = potentia_embedding

        print("Potentia functions successfully patched into Scanpy")

    except ImportError:
        warnings.warn("Scanpy not available for patching")


# Auto-patch when module is imported
_patch_scanpy()
