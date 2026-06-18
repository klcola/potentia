"""
Unit tests for AnnData storage conventions.

Tests verify:
- X_u_pca: direction cosine PCA is stored correctly (proj_kernel angular only)
- X_vector_field: 2D embedding vector field uses X_ prefix
- vector_field: multi-dimensional PCA vector field uses bare key
- No deprecated keys (X_potential, X_vector_field as PCA VF)
"""

import numpy as np
import pytest
import scanpy as sc

from tests.unit.test_stage3 import make_spectral_results


def _make_adata_for_potentia(n_cells=200, n_genes=100, n_pcs=30, random_state=42):
    """Create a small AnnData with PCA for potentia testing."""
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_cells, n_genes))
    adata = sc.AnnData(X)
    sc.pp.pca(adata, n_comps=n_pcs)
    return adata


class TestXUPcaStorage:
    """Tests for X_u_pca storage convention (proj_kernel angular mode)."""

    def test_u_pca_stored_in_obsm_angular(self):
        """X_u_pca should be stored in adata.obsm when using proj_kernel angular."""
        pytest.importorskip("potentia")
        import potentia

        adata = _make_adata_for_potentia(n_cells=100, n_genes=50, n_pcs=20)
        potentia.potentia(
            adata,
            n_neighbors=10,
            n_slow_features=5,
            n_spectral_decomposition_features=11,
            diffusion_time=5,
            embedding_method='proj_kernel',
            kernel_mode='angular',
            use_gpu=False,
        )

        assert 'X_u_pca' in adata.obsm, "X_u_pca should be stored for angular kernel_mode"
        assert adata.obsm['X_u_pca'].shape == (100, 2), \
            f"X_u_pca shape should be (n_cells, embedding_dim), got {adata.obsm['X_u_pca'].shape}"
        assert not np.any(np.isnan(adata.obsm['X_u_pca'])), "X_u_pca should not contain NaN"

    def test_u_pca_not_stored_projective(self):
        """X_u_pca should NOT be stored for projective kernel_mode."""
        pytest.importorskip("potentia")
        import potentia

        adata = _make_adata_for_potentia(n_cells=100, n_genes=50, n_pcs=20)
        potentia.potentia(
            adata,
            n_neighbors=10,
            n_slow_features=5,
            n_spectral_decomposition_features=11,
            diffusion_time=5,
            embedding_method='proj_kernel',
            kernel_mode='projective',
            use_gpu=False,
        )

        assert 'X_u_pca' not in adata.obsm, \
            "X_u_pca should NOT be stored for projective kernel_mode"

    def test_u_pca_not_stored_proj_mds(self):
        """X_u_pca should NOT be stored for proj_mds method (no u_pca_ attribute)."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_mds import ProjectiveMDS

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)
        emb = ProjectiveMDS(
            embedding_dim=2,
            diffusion_time=5,
            n_landmarks=50,
            random_state=42,
        )
        emb.compute_embedding(spectral_results)

        # ProjectiveMDS does not compute direction cosines, so no u_pca_
        assert not hasattr(emb, 'u_pca_') or emb.u_pca_ is None, \
            "u_pca_ should not exist on ProjectiveMDS"

    def test_u_pca_reflects_direction_cosines(self):
        """X_u_pca should be the PCA of direction cosines u (unit vectors)."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_kernel import ProjectiveKernel

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)
        emb = ProjectiveKernel(
            embedding_dim=2,
            diffusion_time=5,
            n_landmarks=50,
            kernel_mode='angular',
            random_state=42,
        )
        embedding = emb.compute_embedding(spectral_results)

        # u_ should be computed and be unit vectors
        assert emb.u_ is not None
        norms = np.linalg.norm(emb.u_, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5), "u_ should be unit vectors"

        # u_pca_ should be computed and be the PCA of u_
        assert emb.u_pca_ is not None
        assert emb.u_pca_.shape == (100, 2)

        # Verify u_pca_ is consistent with manual PCA of u_
        from sklearn.decomposition import PCA
        pca_check = PCA(n_components=2, random_state=42)
        u_pca_check = pca_check.fit_transform(emb.u_)
        # PCA results may differ by sign, check absolute correlation
        for dim in range(2):
            corr = np.abs(np.corrcoef(emb.u_pca_[:, dim], u_pca_check[:, dim])[0, 1])
            assert corr > 0.99, \
                f"u_pca_[:, {dim}] should correlate with manual PCA result, got corr={corr:.4f}"

    def test_u_pca_not_stored_in_uns(self):
        """X_u_pca should be in obsm, not uns."""
        pytest.importorskip("potentia")
        import potentia

        adata = _make_adata_for_potentia(n_cells=100, n_genes=50, n_pcs=20)
        potentia.potentia(
            adata,
            n_neighbors=10,
            n_slow_features=5,
            n_spectral_decomposition_features=11,
            diffusion_time=5,
            embedding_method='proj_kernel',
            kernel_mode='angular',
            use_gpu=False,
        )

        assert 'X_u_pca' in adata.obsm
        # Should not also appear in uns
        if 'potentia' in adata.uns:
            assert 'X_u_pca' not in adata.uns['potentia'], \
                "X_u_pca should be in obsm, not uns"


class TestVectorFieldStorage:
    """Tests for vector_field / X_vector_field storage convention."""

    def test_pca_vector_field_uses_bare_key(self):
        """Multi-dimensional PCA vector field should use 'vector_field' key."""
        pytest.importorskip("potentia")
        import potentia

        adata = _make_adata_for_potentia(n_cells=100, n_genes=50, n_pcs=20)
        potentia.potentia(
            adata,
            n_neighbors=10,
            n_slow_features=5,
            n_spectral_decomposition_features=11,
            diffusion_time=5,
            embedding_method='proj_kernel',
            kernel_mode='angular',
            use_gpu=False,
        )

        assert 'vector_field' in adata.obsm, \
            "PCA vector field should be stored in 'vector_field'"
        # PCA vector field should be multi-dimensional (n_cells, n_pcs)
        assert adata.obsm['vector_field'].ndim == 2, \
            "PCA vector field should be 2D (n_cells, n_features)"
        assert adata.obsm['vector_field'].shape[0] == 100
        assert adata.obsm['vector_field'].shape[1] > 2, \
            f"PCA vector field should be multi-dimensional, got shape {adata.obsm['vector_field'].shape}"

    def test_no_X_vector_field_for_pca(self):
        """X_vector_field should NOT be used for multi-dimensional PCA vector field."""
        pytest.importorskip("potentia")
        import potentia

        adata = _make_adata_for_potentia(n_cells=100, n_genes=50, n_pcs=20)
        potentia.potentia(
            adata,
            n_neighbors=10,
            n_slow_features=5,
            n_spectral_decomposition_features=11,
            diffusion_time=5,
            embedding_method='proj_kernel',
            kernel_mode='angular',
            use_gpu=False,
        )

        # The Python API does not compute 2D vector field, so X_vector_field should not exist
        assert 'vector_field' in adata.obsm
        # X_vector_field should not exist from the Python API alone (no 2D VF computed)
        assert 'X_vector_field' not in adata.obsm, \
            "X_vector_field should not be written by Python API (no 2D VF computed)"

    def test_no_X_potential_in_obsm(self):
        """Potential (scalar) should only be in obs, not duplicated in obsm as X_potential."""
        pytest.importorskip("potentia")
        import potentia

        adata = _make_adata_for_potentia(n_cells=100, n_genes=50, n_pcs=20)
        potentia.potentia(
            adata,
            n_neighbors=10,
            n_slow_features=5,
            n_spectral_decomposition_features=11,
            diffusion_time=5,
            embedding_method='proj_kernel',
            kernel_mode='angular',
            use_gpu=False,
        )

        # Potential should be in obs
        assert 'potential' in adata.obs, "Potential should be in adata.obs"
        # Potential should NOT be in obsm as X_potential (scalar not matrix)
        assert 'X_potential' not in adata.obsm, \
            "X_potential should NOT be in obsm — potential is scalar, use obs['potential']"

    def test_no_X_vector_field_duplicate_for_pca(self):
        """Python API should not write both vector_field AND X_vector_field for PCA VF."""
        pytest.importorskip("potentia")
        import potentia

        adata = _make_adata_for_potentia(n_cells=100, n_genes=50, n_pcs=20)
        potentia.potentia(
            adata,
            n_neighbors=10,
            n_slow_features=5,
            n_spectral_decomposition_features=11,
            diffusion_time=5,
            embedding_method='proj_kernel',
            kernel_mode='angular',
            use_gpu=False,
        )

        # vector_field must exist and be multi-dimensional
        assert 'vector_field' in adata.obsm
        assert adata.obsm['vector_field'].shape[1] > 2
        # X_vector_field should NOT exist as a duplicate of PCA VF
        # (Python API does not compute 2D VF)
        if 'X_vector_field' in adata.obsm:
            # If X_vector_field exists, it must be 2D (embedding space),
            # NOT a copy of the multi-dim PCA vector field
            assert adata.obsm['X_vector_field'].shape[1] == 2, \
                "X_vector_field should only hold 2D embedding vector field"


class TestProjectiveKernelUPcaAttribute:
    """Tests for ProjectiveKernel.u_pca_ instance attribute."""

    def test_angular_mode_sets_u_pca(self):
        """u_pca_ should be set after compute_embedding in angular mode."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_kernel import ProjectiveKernel

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)
        emb = ProjectiveKernel(
            embedding_dim=2,
            diffusion_time=5,
            n_landmarks=50,
            kernel_mode='angular',
            random_state=42,
        )
        emb.compute_embedding(spectral_results)

        assert emb.u_pca_ is not None, "u_pca_ should be set for angular mode"
        assert emb.u_pca_.shape == (100, 2)

    def test_projective_mode_u_pca_is_none(self):
        """u_pca_ should be None after compute_embedding in projective mode."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_kernel import ProjectiveKernel

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)
        emb = ProjectiveKernel(
            embedding_dim=2,
            diffusion_time=5,
            n_landmarks=50,
            kernel_mode='projective',
            random_state=42,
        )
        emb.compute_embedding(spectral_results)

        assert emb.u_pca_ is None, "u_pca_ should be None for projective mode"

    def test_u_pca_dimension_matches_embedding_dim(self):
        """u_pca_ columns should match embedding_dim."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_kernel import ProjectiveKernel

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)

        # embedding_dim=2 (default)
        emb2 = ProjectiveKernel(
            embedding_dim=2, kernel_mode='angular', n_landmarks=50, random_state=42,
        )
        emb2.compute_embedding(spectral_results)
        assert emb2.u_pca_.shape[1] == 2

    def test_u_pca_no_nan(self):
        """u_pca_ should not contain NaN values."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_kernel import ProjectiveKernel

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)
        emb = ProjectiveKernel(
            embedding_dim=2,
            diffusion_time=5,
            n_landmarks=50,
            kernel_mode='angular',
            random_state=42,
        )
        emb.compute_embedding(spectral_results)

        assert not np.any(np.isnan(emb.u_pca_)), "u_pca_ should not contain NaN"

    def test_u_pca_uses_same_random_state(self):
        """u_pca_ should be deterministic given same random_state."""
        pytest.importorskip("potentia")
        from potentia.core.stage3.proj_kernel import ProjectiveKernel

        spectral_results = make_spectral_results(n_cells=100, n_slow=5)

        emb1 = ProjectiveKernel(
            embedding_dim=2, kernel_mode='angular', n_landmarks=50, random_state=42,
        )
        emb1.compute_embedding(spectral_results)

        emb2 = ProjectiveKernel(
            embedding_dim=2, kernel_mode='angular', n_landmarks=50, random_state=42,
        )
        emb2.compute_embedding(spectral_results)

        assert np.allclose(emb1.u_pca_, emb2.u_pca_), \
            "Same random_state should produce identical u_pca_"
