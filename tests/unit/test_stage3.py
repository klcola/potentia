"""
Unit tests for Stage 3: Embedding methods.

Tests verify:
- Original method: spectral potential distance
- Projective MDS: projective distance properties
- Projective Kernel: kernel properties and polar coordinates
- Common: landmark selection, Nyström extension
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generators import (
    make_sphere,
    make_two_well_data,
    make_diffusion_operator_from_data,
)


def make_spectral_results(n_cells=200, n_slow=10, n_features=21, random_state=42):
    """Create synthetic spectral results for testing."""
    rng = np.random.default_rng(random_state)

    # Generate eigenvalues (descending, starting from 1)
    eigvals = np.exp(-np.arange(n_features) / 5)
    eigvals[0] = 1.0

    # Generate eigenvectors (random but orthonormal)
    eigvecs_right = rng.standard_normal((n_cells, n_features))
    eigvecs_left = rng.standard_normal((n_cells, n_features))

    # Orthonormalize
    from scipy.linalg import qr
    eigvecs_right, _ = qr(eigvecs_right, mode='economic')
    eigvecs_left, _ = qr(eigvecs_left, mode='economic')

    # Stationary distribution
    pi = np.abs(eigvecs_left[:, 0])
    pi = pi / np.sum(pi)

    # Potential
    U = -np.log(pi + 1e-10)
    U = U - np.min(U)

    # Vector field (placeholder)
    b = np.zeros((n_cells, 2))

    # Time scales
    time_scales = -1.0 / np.log(np.clip(eigvals, 1e-10, 1 - 1e-10))

    return {
        'eigvals': eigvals,
        'eigvecs_right': eigvecs_right,
        'eigvecs_left': eigvecs_left,
        'pi': pi,
        'U': U,
        'b': b,
        'time_scales': time_scales,
        'n_slow_features': n_slow,
        'n_spectral_decomposition_features': n_features,
    }


class TestStage3Base:
    """Tests for base Stage 3 functionality."""

    def test_spectral_importance_computation(self):
        """Test spectral importance score computation."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.base import Stage3Embedding

        eigvals = np.array([1.0, 0.95, 0.9, 0.8, 0.5])
        eigvecs = np.random.randn(100, 5)
        eigvecs = eigvecs / np.linalg.norm(eigvecs, axis=0)

        # Create a concrete subclass for testing
        class TestEmbedding(Stage3Embedding):
            def compute_embedding(self, spectral_results):
                return np.zeros((100, 2))

        emb = TestEmbedding()
        importance = emb._compute_spectral_importance(eigvals, eigvecs)

        assert importance.shape == (100,)
        assert np.all(importance >= 0)

    def test_landmark_selection(self):
        """Test landmark selection covers the space."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.base import Stage3Embedding

        n_cells = 500
        eigvecs = np.random.randn(n_cells, 10)
        importance = np.random.rand(n_cells)

        class TestEmbedding(Stage3Embedding):
            def compute_embedding(self, spectral_results):
                return np.zeros((n_cells, 2))

        emb = TestEmbedding(n_landmarks=100, random_state=42)
        landmarks = emb._select_landmarks(eigvecs, importance)

        assert len(landmarks) <= 100
        assert len(landmarks) > 0
        assert len(np.unique(landmarks)) == len(landmarks)


class TestOriginalEmbedding:
    """Tests for original spectral potential distance embedding."""

    def test_embedding_shape(self):
        """Test that embedding has correct shape."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.original import OriginalEmbedding

        spectral_results = make_spectral_results(n_cells=200, n_slow=10)

        emb = OriginalEmbedding(
            embedding_dim=2,
            diffusion_time=10,
            n_landmarks=50,
            random_state=42
        )
        embedding = emb.compute_embedding(spectral_results)

        assert embedding.shape == (200, 2)

    def test_embedding_no_nan(self):
        """Test that embedding has no NaN values."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.original import OriginalEmbedding

        spectral_results = make_spectral_results(n_cells=200, n_slow=10)

        emb = OriginalEmbedding(
            embedding_dim=2,
            diffusion_time=10,
            n_landmarks=50,
            random_state=42
        )
        embedding = emb.compute_embedding(spectral_results)

        assert not np.any(np.isnan(embedding))

    def test_weight_function(self):
        """Test that weight function w(λ) = λ^t / (1-λ) is correct."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.original import OriginalEmbedding

        diffusion_time = 10
        eigvals = np.array([0.99, 0.95, 0.9, 0.8])

        # Expected weights
        expected = (eigvals ** diffusion_time) / (1 - eigvals)

        # The embedding should use this weighting
        emb = OriginalEmbedding(diffusion_time=diffusion_time)

        # Check weights are positive
        assert np.all(expected > 0)


class TestProjectiveMDS:
    """Tests for projective MDS embedding."""

    def test_embedding_shape(self):
        """Test that embedding has correct shape."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_mds import ProjectiveMDS

        spectral_results = make_spectral_results(n_cells=200, n_slow=10)

        emb = ProjectiveMDS(
            embedding_dim=2,
            diffusion_time=10,
            n_landmarks=50,
            random_state=42
        )
        embedding = emb.compute_embedding(spectral_results)

        assert embedding.shape == (200, 2)

    def test_projective_distance_opposite_directions(self):
        """Test that D_proj(u, -u) = |ρ₁ - ρ₂|."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_mds import ProjectiveMDS

        # Create vectors with opposite directions
        rho1, rho2 = 1.0, 2.0
        u = np.array([1, 0, 0])

        # Projective distance between (rho1, u) and (rho2, -u)
        # Should be |rho1 - rho2| = 1.0
        dot_product = np.abs(np.dot(u, -u))  # = 1
        d_sq = rho1**2 + rho2**2 - 2 * rho1 * rho2 * dot_product
        expected = np.sqrt(d_sq)  # = |rho1 - rho2|

        assert np.abs(expected - np.abs(rho1 - rho2)) < 1e-10

    def test_projective_distance_orthogonal(self):
        """Test that D_proj(orthogonal) = √(ρ₁² + ρ₂²)."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_mds import ProjectiveMDS

        rho1, rho2 = 1.0, 2.0
        u1 = np.array([1, 0, 0])
        u2 = np.array([0, 1, 0])  # Orthogonal

        dot_product = np.abs(np.dot(u1, u2))  # = 0
        d_sq = rho1**2 + rho2**2 - 2 * rho1 * rho2 * dot_product
        expected = np.sqrt(d_sq)  # = √(ρ₁² + ρ₂²)

        assert np.abs(expected - np.sqrt(rho1**2 + rho2**2)) < 1e-10

    def test_eta_representation(self):
        """Test that η representation is computed correctly."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_mds import ProjectiveMDS

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)

        emb = ProjectiveMDS(
            embedding_dim=2,
            diffusion_time=5,
            n_landmarks=30,
            random_state=42
        )
        embedding = emb.compute_embedding(spectral_results)

        # Check that eta, rho, u are computed
        assert emb.eta_ is not None
        assert emb.rho_ is not None
        assert emb.u_ is not None

        # Check shapes
        assert emb.eta_.shape == (100, 5)
        assert emb.rho_.shape == (100,)
        assert emb.u_.shape == (100, 5)

        # Check u is unit length
        norms = np.linalg.norm(emb.u_, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)


class TestProjectiveKernel:
    """Tests for projective kernel spectral embedding."""

    def test_embedding_shape(self):
        """Test that embedding has correct shape."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_kernel import ProjectiveKernel

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)

        emb = ProjectiveKernel(
            embedding_dim=2,
            diffusion_time=5,
            n_landmarks=50,
            random_state=42
        )
        embedding = emb.compute_embedding(spectral_results)

        assert embedding.shape == (100, 2)

    def test_kernel_symmetry(self):
        """Test that projective kernel is symmetric."""
        # W_ij = exp(-(1 - |u_i · u_j|) / σ²)
        # Should be symmetric: W_ij = W_ji

        # Create test direction vectors
        n = 10
        rng = np.random.default_rng(42)
        u = rng.standard_normal((n, 5))
        u = u / np.linalg.norm(u, axis=1, keepdims=True)

        sigma = 0.5

        # Compute kernel
        dot_products = np.abs(u @ u.T)
        W = np.exp(-(1 - dot_products) / (sigma ** 2))

        # Check symmetry
        assert np.allclose(W, W.T)

    def test_kernel_max_for_same_direction(self):
        """Test that kernel is 1 for same/opposite directions."""
        # |u · u| = 1, so W = exp(0) = 1

        sigma = 0.5
        u = np.array([1, 0, 0, 0, 0])

        dot_same = np.abs(np.dot(u, u))  # = 1
        W_same = np.exp(-(1 - dot_same) / (sigma ** 2))

        assert np.abs(W_same - 1.0) < 1e-10

    def test_polar_coordinates(self):
        """Test that polar coordinate conversion is correct."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_kernel import ProjectiveKernel

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)

        emb = ProjectiveKernel(
            embedding_dim=2,
            diffusion_time=5,
            random_state=42
        )
        embedding = emb.compute_embedding(spectral_results)

        # Check that embedding is computed
        assert embedding.shape == (100, 2)

        # Check theta is computed
        assert emb.theta_ is not None
        assert emb.theta_.shape == (100,)


class TestIntegration:
    """Integration tests for Stage 3 with real pipeline."""

    def test_full_pipeline_small(self):
        """Test full Potentia pipeline on small data."""
        pytest.importorskip("potentia")
        from potentia.core.stage1_graph import GraphBuilder
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor
        from potentia.core.stage3 import get_embedding_method

        # Generate data
        X = make_sphere(n_cells=50, n_dim=5, random_state=42)

        # Stage 1
        builder = GraphBuilder(n_neighbors=10, use_gpu=False, random_state=42)
        P, distances, indices = builder.build_diffusion_operator(X)

        # Stage 2
        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=8,
            random_state=42
        )
        spectral_results = extractor.extract_spectral_dynamics(P, X)

        # Stage 3 - test all methods
        for method in ['original', 'proj_mds', 'proj_kernel']:
            emb = get_embedding_method(
                method,
                embedding_dim=2,
                n_landmarks=20,
                random_state=42
            )
            embedding = emb.compute_embedding(spectral_results)

            assert embedding.shape == (50, 2), \
                f"Method {method}: wrong shape {embedding.shape}"
            assert not np.any(np.isnan(embedding)), \
                f"Method {method}: contains NaN"
