#!/usr/bin/env python3
"""
Potentia Vector Field Quality Comprehensive Evaluation

Compares the quality of PCA-space vector fields and 2D embedding-space vector fields.
"""

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
import scipy.sparse as sp
import os
import argparse
import warnings
warnings.filterwarnings('ignore')


def compute_gradient_pca(X, U, P, reg=1e-8):
    """
    Estimate PCA-space gradient using diffusion probability weights.

    Consistent with the corrected Stage2 vector field computation method.
    """
    n_cells, n_dims = X.shape
    grad = np.zeros((n_cells, n_dims))
    
    P_coo = P.tocoo()
    rows, cols, data = P_coo.row, P_coo.col, P_coo.data
    
    for i in range(n_cells):
        neighbor_mask = rows == i
        neighbor_indices = cols[neighbor_mask]
        p_ij = data[neighbor_mask]
        
        if len(neighbor_indices) < 2:
            continue
        
        dX = X[neighbor_indices] - X[i]
        dU = U[neighbor_indices] - U[i]
        
        W = np.diag(p_ij)
        A = W @ dX
        b_vec = W @ dU
        
        try:
            grad[i] = np.linalg.solve(A.T @ A + reg * np.eye(n_dims), A.T @ b_vec)
        except np.linalg.LinAlgError:
            continue
    
    return grad


def compute_gradient_2d(Y, U, k=15, reg=1e-6):
    """
    Estimate 2D-space gradient using inverse-distance weights.
    """
    n = Y.shape[0]
    grad = np.zeros((n, 2))
    
    nbrs = NearestNeighbors(n_neighbors=k).fit(Y)
    distances, indices = nbrs.kneighbors(Y)
    
    for i in range(n):
        neigh = indices[i, 1:]  # Exclude self
        if len(neigh) < 3:
            continue
        
        dY = Y[neigh] - Y[i]
        dU = U[neigh] - U[i]
        
        w = 1.0 / (distances[i, 1:] + 1e-8)
        W = np.diag(w)
        A = W @ dY
        b_vec = W @ dU
        
        try:
            grad[i] = np.linalg.solve(A.T @ A + reg * np.eye(2), A.T @ b_vec)
        except np.linalg.LinAlgError:
            continue
    
    return grad


def compute_angle(v1, v2):
    """Compute the angle (in radians) between two vectors, handling zero vectors."""
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-10 or n2 < 1e-10:
        return np.nan
    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
    return np.arccos(cos_angle)


def compute_r2(y_true, y_pred, weights=None):
    """Compute weighted coefficient of determination R². """
    if weights is None:
        weights = np.ones(len(y_true))
    
    y_mean = np.average(y_true, weights=weights)
    ss_tot = np.sum(weights * (y_true - y_mean) ** 2)
    ss_res = np.sum(weights * (y_true - y_pred) ** 2)
    
    if ss_tot < 1e-10:
        return np.nan
    return 1 - ss_res / ss_tot


def evaluate_self_consistency(b, grad, name=""):
    """Evaluate consistency between vector field and potential gradient."""
    n = b.shape[0]
    angles = []
    
    for i in range(n):
        if np.linalg.norm(b[i]) < 1e-10 or np.linalg.norm(grad[i]) < 1e-10:
            continue
        # Vector field should point opposite to gradient (b ≈ -∇U)
        angle = compute_angle(b[i], -grad[i])
        if not np.isnan(angle):
            angles.append(angle)
    
    angles = np.array(angles)
    results = {
        'mean_angle_deg': np.mean(angles) * 180 / np.pi if len(angles) > 0 else np.nan,
        'median_angle_deg': np.median(angles) * 180 / np.pi if len(angles) > 0 else np.nan,
        'std_angle_deg': np.std(angles) * 180 / np.pi if len(angles) > 0 else np.nan,
        'n_valid': len(angles)
    }
    
    return results, angles


def evaluate_stability(Y, U, k_values, space='pca', P=None):
    """Evaluate stability of vector field with respect to neighbor count k."""
    n = Y.shape[0]
    vector_fields = {}
    
    for k in k_values:
        if space == 'pca':
            grad = compute_gradient_pca(Y, U, P)
        else:
            grad = compute_gradient_2d(Y, U, k=k)
        vector_fields[k] = -grad  # b = -∇U
    
    # Compute angular variation for each cell
    angle_stds = []
    magnitude_cvs = []
    
    for i in range(n):
        angles_i = []
        mags_i = []
        for k in k_values:
            b = vector_fields[k][i]
            mag = np.linalg.norm(b)
            if mag > 1e-10:
                mags_i.append(mag)
                # Compare with first k value
                if len(angles_i) == 0:
                    ref = b / mag
                else:
                    angle = compute_angle(b / mag, ref)
                    if not np.isnan(angle):
                        angles_i.append(angle)
        
        if len(angles_i) > 0:
            angle_stds.append(np.std(angles_i))
        if len(mags_i) > 1:
            magnitude_cvs.append(np.std(mags_i) / np.mean(mags_i))
    
    return {
        'mean_angle_std': np.mean(angle_stds) * 180 / np.pi if angle_stds else np.nan,
        'mean_mag_cv': np.mean(magnitude_cvs) if magnitude_cvs else np.nan
    }


def evaluate_local_fit(X, U, P, space='pca', k=None):
    """Evaluate local linear goodness-of-fit R². """
    n_cells = X.shape[0]
    r2_values = []
    
    if space == 'pca':
        P_coo = P.tocoo()
        rows, cols, data = P_coo.row, P_coo.col, P_coo.data
    else:
        nbrs = NearestNeighbors(n_neighbors=k).fit(X)
        distances, indices = nbrs.kneighbors(X)
    
    for i in range(n_cells):
        if space == 'pca':
            neighbor_mask = rows == i
            neighbor_indices = cols[neighbor_mask]
            p_ij = data[neighbor_mask]
            if len(neighbor_indices) < 2:
                continue
            dX = X[neighbor_indices] - X[i]
            dU = U[neighbor_indices] - U[i]
            weights = p_ij
        else:
            neigh = indices[i, 1:]
            if len(neigh) < 3:
                continue
            dX = X[neigh] - X[i]
            dU = U[neigh] - U[i]
            weights = 1.0 / (distances[i, 1:] + 1e-8)
        
        # Fit linear model
        W = np.diag(weights)
        A = W @ dX
        b_vec = W @ dU
        
        reg = 1e-6 * np.eye(dX.shape[1])
        try:
            grad = np.linalg.solve(A.T @ A + reg, A.T @ b_vec)
            U_pred = dX @ grad
            r2 = compute_r2(dU, U_pred, weights)
            if not np.isnan(r2):
                r2_values.append(r2)
        except:
            continue
    
    return {
        'mean_r2': np.mean(r2_values) if r2_values else np.nan,
        'median_r2': np.median(r2_values) if r2_values else np.nan,
        'r2_values': r2_values
    }


def evaluate_diffusion_alignment(X, b, P):
    """
    Evaluate consistency between vector field and diffusion process.

    For each cell i, compute:
    align_i = Σ_j P_ij (x_j - x_i) · b_i / ||b_i|| / Σ_j P_ij ||x_j - x_i||
    """
    n_cells = X.shape[0]
    align_values = []
    
    P_coo = P.tocoo()
    rows, cols = P_coo.row, P_coo.col
    
    for i in range(n_cells):
        b_norm = np.linalg.norm(b[i])
        if b_norm < 1e-10:
            continue
        
        neighbor_mask = rows == i
        neighbor_indices = cols[neighbor_mask]
        p_ij = P_coo.data[neighbor_mask]
        
        if len(neighbor_indices) == 0:
            continue
        
        dX = X[neighbor_indices] - X[i]
        b_unit = b[i] / b_norm
        
        # Weighted dot product
        weighted_dot = np.sum(p_ij * (dX @ b_unit))
        weighted_dist = np.sum(p_ij * np.linalg.norm(dX, axis=1))
        
        if weighted_dist > 1e-10:
            align = weighted_dot / weighted_dist
            align_values.append(align)
    
    return {
        'mean_align': np.mean(align_values) if align_values else np.nan,
        'align_values': np.array(align_values)
    }


def evaluate_streamline_convergence(X, U, b, n_steps=5, step_ratio=0.2):
    """
    Evaluate streamline convergence: integrate along the vector field and check if potential decreases.
    """
    n_cells = X.shape[0]
    U_final = []
    
    # Estimate average step size
    avg_dist = np.mean([np.linalg.norm(X[i+1] - X[i]) if i < n_cells-1 else 0 for i in range(min(1000, n_cells))])
    step_size = avg_dist * step_ratio
    
    for i in range(n_cells):
        if np.linalg.norm(b[i]) < 1e-10:
            continue
        
        x = X[i].copy()
        for _ in range(n_steps):
            b_norm = np.linalg.norm(b[int(np.argmin(np.linalg.norm(X - x, axis=1)))])
            if b_norm < 1e-10:
                break
            b_unit = b[int(np.argmin(np.linalg.norm(X - x, axis=1)))] / b_norm
            x = x + step_size * b_unit
        
        # Find nearest cell to endpoint
        dists = np.linalg.norm(X - x, axis=1)
        nearest = np.argmin(dists)
        U_final.append(U[nearest])
    
    if not U_final:
        return {'mean_U_final': np.nan, 'U_decrease_ratio': np.nan}
    
    U_final = np.array(U_final)
    U_start = U[[i for i in range(n_cells) if np.linalg.norm(b[i]) >= 1e-10][:len(U_final)]]
    
    return {
        'mean_U_final': np.mean(U_final),
        'U_decrease_ratio': np.mean(U_final < U_start) if len(U_start) == len(U_final) else np.nan
    }


def evaluate_cross_validation(X, U, b, space='pca', P=None, k=None, test_size=0.2, random_state=42):
    """
    Cross-validation: estimate vector field on training set, validate on test set.
    """
    n_cells = X.shape[0]
    
    # Split data
    train_idx, test_idx = train_test_split(
        np.arange(n_cells), test_size=test_size, random_state=random_state
    )
    
    X_train = X[train_idx]
    U_train = U[train_idx]
    b_train_true = b[train_idx]
    
    X_test = X[test_idx]
    b_test_true = b[test_idx]
    
    # Estimate vector field on training set
    if space == 'pca':
        # Need to recompute P for training set - use neighbor-based approach
        nbrs = NearestNeighbors(n_neighbors=k).fit(X_train)
        b_train_est = np.zeros_like(X_train)
        distances, indices = nbrs.kneighbors(X_train)
        
        for i in range(len(X_train)):
            neigh = indices[i, 1:]
            if len(neigh) < 2:
                continue
            dX = X_train[neigh] - X_train[i]
            dU = U_train[neigh] - U_train[i]
            w = 1.0 / (distances[i, 1:] + 1e-8)
            W = np.diag(w)
            A = W @ dX
            b_vec = W @ dU
            try:
                grad = np.linalg.solve(A.T @ A + 1e-6 * np.eye(X.shape[1]), A.T @ b_vec)
                b_train_est[i] = -grad
            except:
                continue
    else:
        grad = compute_gradient_2d(X_train, U_train, k=k)
        b_train_est = -grad
    
    # Interpolate to test set
    nbrs = NearestNeighbors(n_neighbors=1).fit(X_train)
    _, indices = nbrs.kneighbors(X_test)
    b_test_interp = b_train_est[indices.flatten()]
    
    # Compare
    angle_diffs = []
    for i in range(len(test_idx)):
        if np.linalg.norm(b_test_true[i]) < 1e-10 or np.linalg.norm(b_test_interp[i]) < 1e-10:
            continue
        angle = compute_angle(b_test_true[i], b_test_interp[i])
        if not np.isnan(angle):
            angle_diffs.append(angle)
    
    return {
        'mean_angle_diff': np.mean(angle_diffs) * 180 / np.pi if angle_diffs else np.nan,
        'n_valid': len(angle_diffs)
    }


def plot_results(results, output_dir):
    """Generate evaluation result plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. Angle distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    if 'angles_pca' in results:
        angles_pca = results['angles_pca'] * 180 / np.pi
        axes[0].hist(angles_pca[~np.isnan(angles_pca)], bins=50, alpha=0.7, label='PCA space')
        axes[0].axvline(np.nanmean(angles_pca), color='r', linestyle='--', label=f'Mean: {np.nanmean(angles_pca):.1f}°')
        axes[0].set_xlabel('Angle (degrees)')
        axes[0].set_ylabel('Count')
        axes[0].set_title('PCA Space: Vector Field vs Gradient')
        axes[0].legend()
    
    if 'angles_2d' in results:
        angles_2d = results['angles_2d'] * 180 / np.pi
        axes[1].hist(angles_2d[~np.isnan(angles_2d)], bins=50, alpha=0.7, label='2D space', color='orange')
        axes[1].axvline(np.nanmean(angles_2d), color='r', linestyle='--', label=f'Mean: {np.nanmean(angles_2d):.1f}°')
        axes[1].set_xlabel('Angle (degrees)')
        axes[1].set_ylabel('Count')
        axes[1].set_title('2D Space: Vector Field vs Gradient')
        axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'angle_distribution.png'), dpi=150)
    plt.close()
    
    # 2. R² comparison
    if 'r2_pca' in results and 'r2_2d' in results:
        fig, ax = plt.subplots(figsize=(8, 5))
        data = [results['r2_pca'], results['r2_2d']]
        bp = ax.boxplot(data, labels=['PCA Space', '2D Space'], patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        bp['boxes'][1].set_facecolor('lightyellow')
        ax.set_ylabel('R²')
        ax.set_title('Local Linear Fit Goodness')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'r2_comparison.png'), dpi=150)
        plt.close()
    
    # 3. Alignment distribution
    if 'align_pca' in results:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(results['align_pca'], bins=50, alpha=0.7)
        ax.axvline(0, color='r', linestyle='--')
        ax.set_xlabel('Alignment Score')
        ax.set_ylabel('Count')
        ax.set_title('Vector Field - Diffusion Process Alignment')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'diffusion_alignment.png'), dpi=150)
        plt.close()


def print_summary(results):
    """Print evaluation result summary."""
    print("\n" + "="*70)
    print("Vector Field Quality Evaluation Summary")
    print("="*70)

    print("\n[Self-consistency] Vector field vs potential gradient alignment")
    print("-"*50)
    if 'self_consistency_pca' in results:
        r = results['self_consistency_pca']
        print(f"  PCA space: mean angle = {r['mean_angle_deg']:.2f}° ± {r['std_angle_deg']:.2f}°")
    if 'self_consistency_2d' in results:
        r = results['self_consistency_2d']
        print(f"  2D space:  mean angle = {r['mean_angle_deg']:.2f}° ± {r['std_angle_deg']:.2f}°")

    print("\n[Stability analysis] Sensitivity to neighbor count k")
    print("-"*50)
    if 'stability_pca' in results:
        r = results['stability_pca']
        print(f"  PCA space: mean angle std = {r['mean_angle_std']:.2f}°, magnitude CV = {r['mean_mag_cv']:.3f}")
    if 'stability_2d' in results:
        r = results['stability_2d']
        print(f"  2D space:  mean angle std = {r['mean_angle_std']:.2f}°, magnitude CV = {r['mean_mag_cv']:.3f}")

    print("\n[Local goodness-of-fit] R² statistics")
    print("-"*50)
    if 'local_fit_pca' in results:
        r = results['local_fit_pca']
        print(f"  PCA space: mean R² = {r['mean_r2']:.4f}, median R² = {r['median_r2']:.4f}")
    if 'local_fit_2d' in results:
        r = results['local_fit_2d']
        print(f"  2D space:  mean R² = {r['mean_r2']:.4f}, median R² = {r['median_r2']:.4f}")

    print("\n[Diffusion process consistency]")
    print("-"*50)
    if 'diffusion_alignment' in results:
        r = results['diffusion_alignment']
        print(f"  Mean alignment score = {r['mean_align']:.4f}")

    print("\n[Cross-validation]")
    print("-"*50)
    if 'cv_pca' in results:
        r = results['cv_pca']
        print(f"  PCA space: mean angle difference = {r['mean_angle_diff']:.2f}°")
    if 'cv_2d' in results:
        r = results['cv_2d']
        print(f"  2D space:  mean angle difference = {r['mean_angle_diff']:.2f}°")
    
    print("\n" + "="*70)


def evaluate_vector_fields(adata, output_dir='./evaluation_results/'):
    """
    Main evaluation function: compare quality of two vector fields.
    """
    # Extract data
    X_pca = adata.obsm['X_pca']
    U = adata.obs['potential'].values
    
    # Get vector fields
    b_pca = adata.obsm.get('vector_field', adata.obsm.get('potentia_vector_field_pca'))
    if b_pca is None:
        print("Error: No PCA vector field found in adata.obsm")
        return None
    
    b_2d = adata.obsm.get('X_vector_field', adata.obsm.get('vector_field_2d'))
    Y_embed = adata.obsm.get('X_potentia')
    
    # Get diffusion operator
    P = None
    if 'potentia' in adata.uns and 'stage1' in adata.uns['potentia']:
        P = adata.uns['potentia']['stage1'].get('P')
    if P is None and 'distances' in adata.obsp:
        P = adata.obsp['distances']
    if P is None:
        print("Warning: No diffusion operator found, some evaluations will be skipped")
    
    results = {}
    
    # 1. Self-consistency: vector field vs gradient
    print("1. Computing self-consistency...")
    grad_pca = compute_gradient_pca(X_pca, U, P) if P is not None else None
    
    if grad_pca is not None:
        res_pca, angles_pca = evaluate_self_consistency(b_pca, grad_pca, "PCA")
        results['self_consistency_pca'] = res_pca
        results['angles_pca'] = angles_pca
    
    if b_2d is not None and Y_embed is not None:
        grad_2d = compute_gradient_2d(Y_embed, U, k=15)
        res_2d, angles_2d = evaluate_self_consistency(b_2d, grad_2d, "2D")
        results['self_consistency_2d'] = res_2d
        results['angles_2d'] = angles_2d
    
    # 2. Stability analysis
    print("2. Computing stability analysis...")
    k_values = [5, 10, 15, 20, 25]
    
    if P is not None:
        results['stability_pca'] = evaluate_stability(X_pca, U, k_values, space='pca', P=P)
    
    if Y_embed is not None and b_2d is not None:
        results['stability_2d'] = evaluate_stability(Y_embed, U, k_values, space='2d')
    
    # 3. Local fit goodness
    print("3. Computing local fit goodness...")
    if P is not None:
        results['local_fit_pca'] = evaluate_local_fit(X_pca, U, P, space='pca')
    
    if Y_embed is not None and b_2d is not None:
        results['local_fit_2d'] = evaluate_local_fit(Y_embed, U, None, space='2d', k=15)
    
    # 4. Diffusion alignment
    print("4. Computing diffusion alignment...")
    if P is not None:
        results['diffusion_alignment'] = evaluate_diffusion_alignment(X_pca, b_pca, P)
        if 'align_values' in results['diffusion_alignment']:
            results['align_pca'] = results['diffusion_alignment']['align_values']
    
    # 5. Streamline convergence (optional, can be slow)
    # print("5. Computing streamline convergence...")
    # results['streamline_pca'] = evaluate_streamline_convergence(X_pca, U, b_pca)
    
    # 6. Cross-validation
    print("6. Computing cross-validation...")
    results['cv_pca'] = evaluate_cross_validation(X_pca, U, b_pca, space='pca', P=P, k=15)
    
    if Y_embed is not None and b_2d is not None:
        results['cv_2d'] = evaluate_cross_validation(Y_embed, U, b_2d, space='2d', k=15)
    
    # Print summary
    print_summary(results)
    
    # Generate plots
    print(f"\nGenerating plots in {output_dir}...")
    plot_results(results, output_dir)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Potentia vector field quality evaluation')
    parser.add_argument('input', help='Stage 2/3 output h5ad file')
    parser.add_argument('--output_dir', default='./evaluation_results/', help='Output directory')
    args = parser.parse_args()
    
    print(f"Loading data from {args.input}...")
    adata = sc.read_h5ad(args.input)
    
    evaluate_vector_fields(adata, args.output_dir)
    
    print(f"\nEvaluation completed. Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()
