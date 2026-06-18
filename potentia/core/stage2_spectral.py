"""
Stage 2: Spectral dynamics information extraction for Potentia algorithm.

This module implements the spectral decomposition of the diffusion operator
to extract slow variables, potential landscape, and vector field.

Mathematical Foundation (from design/core.md):
=============================================

Spectral Decomposition:
-----------------------
P φ_k = λ_k φ_k    (right eigenvectors)
ψ_k^T P = λ_k ψ_k^T  (left eigenvectors)

Eigenvalues sorted: 1 = λ_0 > λ_1 ≥ λ_2 ≥ ... ≥ 0

Key Properties:
---------------
1. Stationary distribution: π = ψ_0 (normalized to sum to 1)
2. Biorthogonality: ⟨ψ_k, φ_l⟩ = δ_kl
3. Time scale: τ_k = -1 / log(λ_k)
4. Potential: U_i = -log(π_i)
5. Vector field: b ≈ -∇U

Slow vs Fast Variables:
-----------------------
- Slow variables (k=1..m): λ_k ≈ 1, large τ_k → cell identity
- Fast variables (k=m+1..): λ_k ≪ 1, small τ_k → cell state
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs
from typing import Dict, Tuple, Optional, Literal
import warnings


class SpectralDynamicsExtractor:
    """
    Extract spectral dynamics information from diffusion operator.

    This class implements the second stage of Potentia, performing spectral
    decomposition to extract slow variables, time scales, potential landscape,
    and vector field.

    Parameters
    ----------
    n_slow_features : int, default=10
        Number of slow features to extract (cell identity features).
    n_spectral_decomposition_features : int, default=21
        Total number of spectral features to compute.
        Fast features = n_spectral_decomposition_features - n_slow_features.
    tol : float, default=1e-8
        Tolerance for eigenvalue solver convergence.
    maxiter : int, default=2000
        Maximum iterations for eigenvalue solver.
    random_state : int, default=42
        Random seed for reproducibility.
    eigenvector_sign_fix : bool, default=True
        Whether to apply sign convention to eigenvectors.
    right_sign_method : {'max_abs', 'reference', 'none'}, default='max_abs'
        Method for fixing right eigenvector signs.
    left_sign_method : {'max_abs', 'reference', 'stationary', 'none'}, default='stationary'
        Method for fixing left eigenvector signs.
    """

    def __init__(
        self,
        n_slow_features: int = 10,
        n_spectral_decomposition_features: int = 21,
        tol: float = 1e-8,
        maxiter: int = 2000,
        random_state: int = 42,
        eigenvector_sign_fix: bool = True,
        right_sign_method: Literal['max_abs', 'reference', 'none'] = 'max_abs',
        left_sign_method: Literal['max_abs', 'reference', 'stationary', 'none'] = 'stationary',
        sign_reference_vector: Optional[np.ndarray] = None,
    ):
        self.n_slow_features = n_slow_features
        self.n_spectral_decomposition_features = n_spectral_decomposition_features
        self.tol = tol
        self.maxiter = maxiter
        self.random_state = random_state
        self.eigenvector_sign_fix = eigenvector_sign_fix
        self.right_sign_method = right_sign_method
        self.left_sign_method = left_sign_method
        self.sign_reference_vector = sign_reference_vector

        # Results stored after fitting
        self.eigvals_: Optional[np.ndarray] = None
        self.eigvecs_right_: Optional[np.ndarray] = None
        self.eigvecs_left_: Optional[np.ndarray] = None
        self.pi_: Optional[np.ndarray] = None
        self.U_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None
        self.time_scales_: Optional[np.ndarray] = None

    def extract_spectral_dynamics(
        self,
        P: sp.csr_matrix,
        X_pca: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Extract spectral dynamics from diffusion operator.

        Parameters
        ----------
        P : scipy.sparse.csr_matrix
            Diffusion operator from Stage 1 (row-stochastic).
        X_pca : np.ndarray, optional
            PCA coordinates for vector field estimation.

        Returns
        -------
        spectral_results : dict
            Dictionary containing eigenvalues, eigenvectors, stationary
            distribution, potential, vector field, and time scales.
        """
        n_cells = P.shape[0]

        print("Stage 2: Performing spectral decomposition...")

        # Step 1: Spectral decomposition
        eigvals, eigvecs_right, eigvecs_left = self._spectral_decomposition(P, n_cells)

        # Step 2: Compute stationary distribution and potential
        print("Stage 2: Computing potential landscape...")
        pi, U = self._compute_potential_landscape(eigvecs_left)

        # Step 3: Compute characteristic time scales
        time_scales = self._compute_time_scales(eigvals)

        # Step 4: Estimate vector field
        print("Stage 2: Estimating vector field...")
        if X_pca is not None:
            b = self._estimate_vector_field(U, X_pca, P)
        else:
            b = self._estimate_vector_field_simple(U, P)
            warnings.warn(
                "Using simplified vector field estimation. "
                "Provide PCA coordinates for better accuracy."
            )

        # --- Post-process vector field for numerical stability ---
        if b is not None:
            # Ensure b is 2D array (n_cells, n_dims)
            if b.ndim == 1:
                b = b.reshape(-1, 1)
            # Replace NaN or Inf with 0
            b = np.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)

        # Step 5: Enforce biorthogonality
        eigvecs_right, eigvecs_left = self._enforce_biorthogonality(
            eigvecs_right, eigvecs_left
        )

        # Store results
        self.eigvals_ = eigvals
        self.eigvecs_right_ = eigvecs_right
        self.eigvecs_left_ = eigvecs_left
        self.pi_ = pi
        self.U_ = U
        self.b_ = b
        self.time_scales_ = time_scales

        # Package results
        spectral_results = {
            'eigvals': eigvals,
            'eigvecs_right': eigvecs_right,
            'eigvecs_left': eigvecs_left,
            'pi': pi,
            'U': U,
            'b': b,
            'time_scales': time_scales,
            'n_slow_features': self.n_slow_features,
            'n_spectral_decomposition_features': self.n_spectral_decomposition_features,
        }

        # Validate results
        validation_metrics = self._validate_spectral_results(P, spectral_results)
        spectral_results['validation_metrics'] = validation_metrics

        # Print summary
        self._print_spectral_summary(spectral_results)

        return spectral_results

    def _spectral_decomposition(
        self,
        P: sp.csr_matrix,
        n_cells: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform spectral decomposition of the diffusion operator.

        Computes both right eigenvectors (φ_k) and left eigenvectors (ψ_k)
        satisfying:
            P φ_k = λ_k φ_k
            ψ_k^T P = λ_k ψ_k^T

        Parameters
        ----------
        P : scipy.sparse.csr_matrix
            Row-stochastic diffusion operator.
        n_cells : int
            Number of cells.

        Returns
        -------
        eigvals : np.ndarray
            Eigenvalues sorted in descending order.
        eigvecs_right : np.ndarray
            Right eigenvectors (columns).
        eigvecs_left : np.ndarray
            Left eigenvectors (columns).
        """
        k = min(self.n_spectral_decomposition_features, n_cells - 2)

        # Ensure P is float64 for numerical stability
        P = P.astype(np.float64)

        try:
            # Compute right eigenvectors: P φ = λ φ
            eigvals_right, eigvecs_right = eigs(
                P, k=k, which='LM', tol=self.tol, maxiter=self.maxiter
            )

            # Compute left eigenvectors: P^T ψ = λ ψ  (equivalent to ψ^T P = λ ψ^T)
            eigvals_left, eigvecs_left = eigs(
                P.T, k=k, which='LM', tol=self.tol, maxiter=self.maxiter
            )

        except Exception as e:
            warnings.warn(f"Sparse eigendecomposition failed: {e}. Using dense fallback.")
            P_dense = P.toarray()
            eigvals_right, eigvecs_right = np.linalg.eig(P_dense)
            eigvals_left, eigvecs_left = np.linalg.eig(P_dense.T)

            # Sort and truncate
            idx_right = np.argsort(np.real(eigvals_right))[::-1][:k]
            idx_left = np.argsort(np.real(eigvals_left))[::-1][:k]
            eigvals_right = eigvals_right[idx_right]
            eigvals_right = np.real(eigvals_right)
            eigvecs_right = np.real(eigvecs_right[:, idx_right])
            eigvals_left = eigvals_left[idx_left]
            eigvals_left = np.real(eigvals_left)
            eigvecs_left = np.real(eigvecs_left[:, idx_left])

        # Extract real parts (eigenvalues of stochastic matrices are real)
        eigvals = np.real(eigvals_right)
        eigvecs_right = np.real(eigvecs_right)
        eigvecs_left = np.real(eigvecs_left)

        # Sort by eigenvalue magnitude (descending)
        idx_sorted = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx_sorted]
        eigvecs_right = eigvecs_right[:, idx_sorted]

        # Match left eigenvectors to right eigenvectors
        # For the same eigenvalue, the left and right eigenvectors should correspond
        eigvecs_left = self._match_left_eigenvectors(eigvals, eigvecs_left, eigvals_right, eigvecs_left)

        # Normalize eigenvectors
        eigvecs_right = self._normalize_eigenvectors(eigvecs_right)
        eigvecs_left = self._normalize_eigenvectors(eigvecs_left)

        # Apply sign convention
        if self.eigenvector_sign_fix:
            eigvecs_right = self._fix_eigenvectors_sign(
                eigvecs_right, self.right_sign_method, self.sign_reference_vector
            )

            # For left eigenvectors, use stationary distribution method if specified
            if self.left_sign_method == 'stationary':
                # π = ψ_0 (already positive from absolute value)
                pi = np.abs(eigvecs_left[:, 0])
                pi = pi / np.sum(pi)
                eigvecs_left = self._fix_eigenvectors_sign(
                    eigvecs_left, self.left_sign_method, self.sign_reference_vector, pi
                )
            else:
                eigvecs_left = self._fix_eigenvectors_sign(
                    eigvecs_left, self.left_sign_method, self.sign_reference_vector
                )

        return eigvals, eigvecs_right, eigvecs_left

    def _match_left_eigenvectors(
        self,
        eigvals_sorted: np.ndarray,
        eigvecs_left: np.ndarray,
        eigvals_left: np.ndarray,
        eigvecs_left_original: np.ndarray
    ) -> np.ndarray:
        """
        Match left eigenvectors to the sorted eigenvalues.

        This ensures that left eigenvectors correspond to the same eigenvalues
        as the right eigenvectors.
        """
        n_eig = len(eigvals_sorted)
        matched_left = np.zeros_like(eigvecs_left)

        for i, lam in enumerate(eigvals_sorted):
            # Find matching eigenvalue in left eigenvectors
            idx = np.argmin(np.abs(eigvals_left - lam))
            matched_left[:, i] = eigvecs_left_original[:, idx]

        return matched_left

    def _normalize_eigenvectors(self, eigenvectors: np.ndarray) -> np.ndarray:
        """Normalize eigenvectors to unit L2 norm."""
        norms = np.linalg.norm(eigenvectors, axis=0)
        norms = np.maximum(norms, 1e-12)  # Avoid division by zero
        return eigenvectors / norms

    def _fix_eigenvectors_sign(
        self,
        eigvecs: np.ndarray,
        method: str,
        reference_vector: Optional[np.ndarray] = None,
        stationary_dist: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Apply sign convention to eigenvector matrix columns."""
        n_vectors = eigvecs.shape[1]
        eigvecs_fixed = eigvecs.copy()

        for i in range(n_vectors):
            vec = eigvecs[:, i]

            if method == 'none':
                continue
            elif method == 'max_abs':
                # Ensure element with maximum absolute value is positive
                max_idx = np.argmax(np.abs(vec))
                if vec[max_idx] < 0:
                    eigvecs_fixed[:, i] = -vec
            elif method == 'reference':
                if reference_vector is None:
                    continue
                inner = np.dot(vec, reference_vector)
                if inner < 0:
                    eigvecs_fixed[:, i] = -vec
            elif method == 'stationary':
                if stationary_dist is None or i == 0:
                    continue  # Skip k=0 (π is always positive)
                # Ensure Σ_i π_i ψ_k(i) ≤ 0 for k ≥ 1
                weighted_sum = np.sum(stationary_dist * vec)
                if weighted_sum > 0:
                    eigvecs_fixed[:, i] = -vec

        return eigvecs_fixed

    def _enforce_biorthogonality(
        self,
        eigvecs_right: np.ndarray,
        eigvecs_left: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Enforce biorthogonality condition: ⟨ψ_k, φ_l⟩ = δ_kl.

        This adjusts the left eigenvectors to ensure they form a biorthogonal
        set with the right eigenvectors.
        """
        n_vectors = eigvecs_right.shape[1]

        # Compute Gram matrix: M_kl = ⟨ψ_k, φ_l⟩
        gram = eigvecs_left.T @ eigvecs_right

        # Apply correction to left eigenvectors
        # We solve for a transformation that makes Gram = I
        try:
            # Use Cholesky-like correction
            correction = np.linalg.inv(gram)
            eigvecs_left_corrected = eigvecs_left @ correction.T

            ## Re-normalize
            #norms = np.linalg.norm(eigvecs_left_corrected, axis=0)
            #norms = np.maximum(norms, 1e-12)
            #eigvecs_left_corrected = eigvecs_left_corrected / norms

            return eigvecs_right, eigvecs_left_corrected
        except np.linalg.LinAlgError:
            warnings.warn("Could not enforce biorthogonality. Using uncorrected eigenvectors.")
            return eigvecs_right, eigvecs_left

    def _compute_potential_landscape(
        self,
        eigvecs_left: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute stationary distribution and potential landscape.

        Stationary distribution: π = ψ_0 (normalized to sum to 1)
        Potential: U = -log(π)

        Parameters
        ----------
        eigvecs_left : np.ndarray
            Left eigenvectors (ψ_k as columns).

        Returns
        -------
        pi : np.ndarray
            Stationary distribution (sums to 1, all positive).
        U : np.ndarray
            Potential landscape.
        """
        # Stationary distribution is the first left eigenvector
        psi_0 = eigvecs_left[:, 0]

        # Ensure positivity (theoretical guarantee for stochastic matrices)
        pi = np.abs(psi_0)

        # Normalize to probability distribution
        pi = pi / np.sum(pi)

        # Add small constant for numerical stability
        pi_safe = np.maximum(pi, 1e-12)

        # Potential: U = -log(π)
        U = -np.log(pi_safe)

        # Center potential for interpretability
        U = U - np.min(U)

        return pi, U

    def _compute_time_scales(self, eigvals: np.ndarray) -> np.ndarray:
        """
        Compute characteristic time scales from eigenvalues.

        τ_k = -1 / log(λ_k)

        Time scale represents the number of diffusion steps for mode k
        to decay to 1/e of its initial amplitude.

        Parameters
        ----------
        eigvals : np.ndarray
            Eigenvalues sorted in descending order.

        Returns
        -------
        time_scales : np.ndarray
            Characteristic time scales.
        """
        # Clip eigenvalues to avoid numerical issues
        eigvals_clipped = np.clip(eigvals, 1e-10, 1 - 1e-10)

        # Compute time scales
        log_vals = np.log(eigvals_clipped)
        log_vals = np.clip(log_vals, -100, -1e-10)  # Avoid log(1) = 0

        time_scales = -1.0 / log_vals

        # Cap extremely large time scales
        time_scales = np.minimum(time_scales, 1e8)

        return time_scales

    def _estimate_vector_field(
        self,
        U: np.ndarray,
        X_pca: np.ndarray,
        P: sp.csr_matrix
    ) -> np.ndarray:
        """
        Estimate vector field as gradient of potential.

        The vector field b ≈ -∇U represents the average direction and
        magnitude of gene expression change.

        Uses transition probabilities from diffusion operator as weights
        for gradient estimation, ensuring consistency with manifold geometry.

        Parameters
        ----------
        U : np.ndarray
            Potential landscape.
        X_pca : np.ndarray
            PCA coordinates.
        P : scipy.sparse.csr_matrix
            Diffusion operator (row-stochastic, provides neighbor structure and weights).

        Returns
        -------
        b : np.ndarray
            Vector field at each cell.
        """
        n_cells, n_dims = X_pca.shape
        b = np.zeros((n_cells, n_dims))

        # Get neighbor structure and transition probabilities from diffusion operator
        P_coo = P.tocoo()
        rows, cols, data = P_coo.row, P_coo.col, P_coo.data

        for i in range(n_cells):
            # Find neighbors of cell i and their transition probabilities
            neighbor_mask = rows == i
            neighbor_indices = cols[neighbor_mask]
            p_ij = data[neighbor_mask]  # transition probabilities

            # Need at least 2 neighbors for gradient estimation
            if len(neighbor_indices) < 2:
                continue

            # Compute gradient using weighted least squares with transition probabilities
            X_neighbors = X_pca[neighbor_indices]
            U_neighbors = U[neighbor_indices]

            gradient = self._compute_gradient_weighted_ls(
                X_pca[i], X_neighbors, U[i], U_neighbors, p_ij
            )
            b[i] = -gradient  # b ≈ -∇U

        return b

    def _estimate_vector_field_simple(
        self,
        U: np.ndarray,
        P: sp.csr_matrix
    ) -> np.ndarray:
        """Simplified vector field estimation without coordinates."""
        n_cells = len(U)
        b = np.zeros((n_cells, 1))

        P_dense = P.toarray()

        for i in range(n_cells):
            U_weighted = np.sum(P_dense[i, :] * U)
            b[i, 0] = -(U_weighted - U[i])

        return b

    def _compute_gradient_weighted_ls(
        self,
        X_i: np.ndarray,
        X_neighbors: np.ndarray,
        U_i: float,
        U_neighbors: np.ndarray,
        weights: np.ndarray = None
    ) -> np.ndarray:
        """
        Compute gradient using weighted least squares.

        Parameters
        ----------
        X_i : np.ndarray
            Coordinates of cell i.
        X_neighbors : np.ndarray
            Coordinates of neighboring cells.
        U_i : float
            Potential at cell i.
        U_neighbors : np.ndarray
            Potential at neighboring cells.
        weights : np.ndarray, optional
            Weights for each neighbor. If None, use inverse distance weighting.
            For PCA space, should be transition probabilities from diffusion operator.

        Returns
        -------
        gradient : np.ndarray
            Estimated gradient vector.
        """
        n_dims = X_i.shape[0]

        dX = X_neighbors - X_i
        dU = U_neighbors - U_i

        if np.max(np.abs(dU)) < 1e-8:
            return np.zeros(n_dims)

        # Use provided weights or compute from distances
        if weights is None:
            # Fallback: inverse distance weighting
            distances = np.linalg.norm(dX, axis=1)
            distances = np.maximum(distances, 1e-8)
            weights = 1.0 / distances
        
        # Normalize weights
        weights = weights / np.max(weights)

        # Weighted least squares
        W = np.diag(weights)
        A = W @ dX
        b_vec = W @ dU

        try:
            reg = 1e-8 * np.eye(n_dims)
            gradient = np.linalg.solve(A.T @ A + reg, A.T @ b_vec)
            return gradient
        except np.linalg.LinAlgError:
            return np.zeros(n_dims)

    def _validate_spectral_results(
        self,
        P: sp.csr_matrix,
        results: Dict
    ) -> Dict:
        """Validate spectral decomposition results."""
        metrics = {}

        eigvals = results['eigvals']
        eigvecs_right = results['eigvecs_right']
        eigvecs_left = results['eigvecs_left']
        pi = results['pi']

        # Eigenvalue checks
        metrics['largest_eigenvalue'] = float(eigvals[0])
        metrics['eigenvalue_close_to_1'] = abs(eigvals[0] - 1.0) < 1e-6

        # Stationary distribution checks
        metrics['pi_sum'] = float(np.sum(pi))
        metrics['pi_min'] = float(np.min(pi))
        metrics['pi_positive'] = np.all(pi > 0)

        # Verify π^T P = π^T
        if P.shape[0] <= 5000:  # Only for smaller matrices
            pi_P = pi @ P.toarray()
            pi_diff = np.max(np.abs(pi_P - pi))
            metrics['stationary_verification'] = float(pi_diff)

        # Biorthogonality check
        gram = eigvecs_left.T @ eigvecs_right
        gram_identity_diff = np.max(np.abs(gram - np.eye(gram.shape[0])))
        metrics['biorthogonality_error'] = float(gram_identity_diff)

        # Vector field statistics
        b_norms = np.linalg.norm(results['b'], axis=1)
        metrics['vector_field_mean_norm'] = float(np.mean(b_norms))
        metrics['vector_field_max_norm'] = float(np.max(b_norms))

        return metrics

    def _print_spectral_summary(self, results: Dict):
        """Print summary of spectral decomposition results."""
        print("\n=== Spectral Dynamics Summary ===")
        print(f"Number of slow features: {results['n_slow_features']}")
        print(f"Largest eigenvalue: {results['eigvals'][0]:.6f}")
        print(f"Second eigenvalue: {results['eigvals'][1]:.6f}")
        print(f"Time scales (slow): {results['time_scales'][1]:.2f} to {results['time_scales'][results['n_slow_features']]:.2f}")
        print(f"Potential range: {np.min(results['U']):.2f} to {np.max(results['U']):.2f}")

        metrics = results.get('validation_metrics', {})
        if 'biorthogonality_error' in metrics:
            print(f"Biorthogonality error: {metrics['biorthogonality_error']:.2e}")
        print("=" * 40)

    def get_slow_features(self) -> np.ndarray:
        """Return slow feature matrix (cell identity coordinates)."""
        if self.eigvecs_right_ is None:
            raise ValueError("Run extract_spectral_dynamics first")
        return self.eigvecs_right_[:, 1:self.n_slow_features + 1]

    def get_fast_features(self) -> np.ndarray:
        """Return fast feature matrix (cell state coordinates)."""
        if self.eigvecs_right_ is None:
            raise ValueError("Run extract_spectral_dynamics first")
        n_slow = self.n_slow_features
        n_total = self.eigvecs_right_.shape[1]
        if n_total > n_slow + 1:
            return self.eigvecs_right_[:, n_slow + 1:]
        return None


def extract_spectral_dynamics(
    P: sp.csr_matrix,
    n_slow_features: int = 10,
    n_spectral_decomposition_features: int = 21,
    X_pca: Optional[np.ndarray] = None,
    random_state: int = 42
) -> Dict:
    """
    Convenience function for spectral dynamics extraction.

    Parameters
    ----------
    P : scipy.sparse.csr_matrix
        Diffusion operator.
    n_slow_features : int
        Number of slow features.
    n_spectral_decomposition_features : int
        Total spectral features to compute.
    X_pca : np.ndarray, optional
        PCA coordinates for vector field estimation.
    random_state : int
        Random seed.

    Returns
    -------
    results : dict
        Spectral dynamics results.
    """
    extractor = SpectralDynamicsExtractor(
        n_slow_features=n_slow_features,
        n_spectral_decomposition_features=n_spectral_decomposition_features,
        random_state=random_state
    )
    return extractor.extract_spectral_dynamics(P, X_pca)
