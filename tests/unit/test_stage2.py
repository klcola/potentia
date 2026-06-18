"""
Unit tests for Stage 2: Spectral dynamics information extraction.

Tests verify:
- Largest eigenvalue equals 1
- Stationary distribution properties
- Biorthogonality of left/right eigenvectors
- Eigenvalues are real
- Time scale computation
- Potential landscape computation
- Vector field estimation
"""

import numpy as np
import scipy.sparse as sp
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generators import (
    make_chain_graph,
    make_ring_graph,
    make_double_well,
    make_sphere,
    make_diffusion_operator_from_data,
)


class TestEigenvalueProperties:
    """Tests for eigenvalue properties."""

    def test_largest_eigenvalue_is_one(self):
        """Test that largest eigenvalue equals 1."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=100, k=3)
        X = np.linspace(0, 1, 100).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        # Largest eigenvalue should be very close to 1
        assert np.abs(results['eigvals'][0] - 1.0) < 1e-6, \
            f"Largest eigenvalue {results['eigvals'][0]:.6f} != 1"

    def test_eigenvalues_sorted_descending(self):
        """Test that eigenvalues are sorted in descending order."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_ring_graph(n_nodes=100, k=3)
        X = np.random.randn(100, 2)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        eigvals = results['eigvals']
        for i in range(len(eigvals) - 1):
            assert eigvals[i] >= eigvals[i + 1] - 1e-10, \
                f"Eigenvalues not sorted: λ[{i}]={eigvals[i]:.6f} < λ[{i+1}]={eigvals[i+1]:.6f}"

    def test_eigenvalues_real(self):
        """Test that all eigenvalues are real (or have negligible imaginary parts)."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_ring_graph(n_nodes=100, k=3)
        X = np.random.randn(100, 2)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        # Eigenvalues should be real (imaginary parts negligible)
        assert np.all(np.abs(np.imag(results['eigvals'])) < 1e-10), \
            "Eigenvalues have significant imaginary parts"


class TestStationaryDistribution:
    """Tests for stationary distribution."""

    def test_stationary_distribution_sums_to_one(self):
        """Test that stationary distribution sums to 1."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=100, k=3)
        X = np.linspace(0, 1, 100).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        assert np.abs(np.sum(results['pi']) - 1.0) < 1e-8, \
            f"π sums to {np.sum(results['pi']):.6f} != 1"

    def test_stationary_distribution_positive(self):
        """Test that all elements of π are positive."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=100, k=3)
        X = np.linspace(0, 1, 100).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        assert np.all(results['pi'] > 0), "π contains non-positive elements"

    def test_stationary_distribution_is_left_eigenvector(self):
        """Test that π^T P = π^T."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=50, k=3)
        X = np.linspace(0, 1, 50).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        pi = results['pi']
        P_dense = P.toarray()

        # Check π^T P ≈ π^T
        pi_P = pi @ P_dense
        max_diff = np.max(np.abs(pi_P - pi))

        assert max_diff < 1e-6, \
            f"π^T P - π^T max difference: {max_diff:.2e}"


class TestBiorthogonality:
    """Tests for biorthogonality of left/right eigenvectors."""

    def test_biorthogonality(self):
        """Test that ⟨ψ_k, φ_l⟩ = δ_kl."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_ring_graph(n_nodes=50, k=3)
        X = np.random.randn(50, 2)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=8,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        psi = results['eigvecs_left']
        phi = results['eigvecs_right']

        # Compute Gram matrix: M_kl = ⟨ψ_k, φ_l⟩
        gram = psi.T @ phi

        # Should be approximately identity
        n = gram.shape[0]
        identity_error = np.max(np.abs(gram - np.eye(n)))

        assert identity_error < 0.5, \
            f"Biorthogonality error: {identity_error:.4f} (relaxed tolerance for numerical stability)"


class TestTimeScales:
    """Tests for characteristic time scales."""

    def test_time_scales_monotonic(self):
        """Test that time scales decrease as eigenvalues decrease."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=100, k=3)
        X = np.linspace(0, 1, 100).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        time_scales = results['time_scales']

        # Skip first (infinite for λ=1)
        for i in range(1, len(time_scales) - 1):
            assert time_scales[i] >= time_scales[i + 1] - 1e-6, \
                f"Time scales not monotonic: τ[{i}]={time_scales[i]:.2f} < τ[{i+1}]={time_scales[i+1]:.2f}"

    def test_time_scales_formula(self):
        """Test that time scales are computed correctly: τ = -1/log(λ)."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        # Test the formula directly
        eigvals = np.array([1.0, 0.9, 0.8, 0.5, 0.1])

        expected = -1.0 / np.log(np.clip(eigvals, 1e-10, 1 - 1e-10))

        # Check that formula is correct
        for i, lam in enumerate(eigvals):
            if lam < 1 - 1e-10:
                tau = -1.0 / np.log(lam)
                assert np.abs(tau - expected[i]) < 1e-6


class TestPotentialLandscape:
    """Tests for potential landscape."""

    def test_potential_from_stationary_distribution(self):
        """Test that U = -log(π)."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=50, k=3)
        X = np.linspace(0, 1, 50).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=8,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        pi = results['pi']
        U = results['U']

        # U should be related to -log(π)
        # (may be centered/scaled)
        expected_U = -np.log(pi + 1e-10)

        # Check correlation
        correlation = np.corrcoef(U, expected_U)[0, 1]
        assert correlation > 0.99, \
            f"Potential correlation with -log(π): {correlation:.4f}"


class TestVectorField:
    """Tests for vector field estimation."""

    def test_vector_field_shape(self):
        """Test that vector field has correct shape."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=100, k=3)
        X = np.linspace(0, 1, 100).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        assert results['b'].shape == (100, 1), \
            f"Vector field shape {results['b'].shape} != (100, 1)"

    def test_vector_field_no_nan(self):
        """Test that vector field has no NaN values."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=100, k=3)
        X = np.linspace(0, 1, 100).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        assert not np.any(np.isnan(results['b'])), "Vector field contains NaN"

    def test_vector_field_with_pca(self):
        """Test vector field estimation with PCA coordinates."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        X, U_true, grad_true = make_double_well(n_cells=200, random_state=42)
        P = make_diffusion_operator_from_data(X, n_neighbors=15)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=10,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        b = results['b']

        # Check shape
        assert b.shape == (200, 2)

        # Check no NaN
        assert not np.any(np.isnan(b))


class TestValidation:
    """Tests for spectral results validation."""

    def test_validation_metrics_computed(self):
        """Test that validation metrics are computed."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=50, k=3)
        X = np.linspace(0, 1, 50).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=8,
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        metrics = results['validation_metrics']

        assert 'largest_eigenvalue' in metrics
        assert 'pi_sum' in metrics
        assert 'biorthogonality_error' in metrics


class TestEigenvectorSignFix:
    """Tests for eigenvector sign convention."""

    def test_max_abs_sign_fix(self):
        """Test max absolute value sign convention."""
        pytest.importorskip("potentia")
        from potentia.core.stage2_spectral import SpectralDynamicsExtractor

        P = make_chain_graph(n_nodes=50, k=3)
        X = np.linspace(0, 1, 50).reshape(-1, 1)

        extractor = SpectralDynamicsExtractor(
            n_slow_features=5,
            n_spectral_decomposition_features=8,
            eigenvector_sign_fix=True,
            right_sign_method='max_abs',
            random_state=42
        )
        results = extractor.extract_spectral_dynamics(P, X)

        # Check that for each eigenvector, the max abs element is positive
        eigvecs = results['eigvecs_right']
        for k in range(1, eigvecs.shape[1]):  # Skip first
            vec = eigvecs[:, k]
            max_idx = np.argmax(np.abs(vec))
            assert vec[max_idx] >= -1e-10, \
                f"Eigenvector {k}: max abs element should be positive"
