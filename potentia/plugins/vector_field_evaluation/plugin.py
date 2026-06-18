"""
Vector field evaluation plugin implementation.

This plugin evaluates vector field quality through multiple metrics:
- Self-consistency: alignment between vector field and potential gradient
- Stability: sensitivity to neighbor count k
- Local fit goodness: R² statistics
- Diffusion process alignment
- Cross-validation
"""

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
import scipy.sparse as sp
import os
import warnings
warnings.filterwarnings('ignore')


def setup_parser(parser):
    """Setup argument parser for this plugin."""
    parser.add_argument('input', help='Input AnnData file (.h5ad) with Stage 2/3 results')
    parser.add_argument('--output-dir', default='./vector_field_evaluation/',
                       help='Output directory for evaluation results (default: ./vector_field_evaluation/)')
    parser.add_argument('--k-values', default='5,10,15,20,25',
                       help='Comma-separated k values for stability analysis (default: 5,10,15,20,25)')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='Test set size for cross-validation (default: 0.2)')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--dpi', type=int, default=150,
                       help='DPI for output figures (default: 150)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')


def run(adata, args):
    """
    Run vector field evaluation.
    
    Parameters
    ----------
    adata : AnnData
        AnnData object with Stage 2/3 results
    args : argparse.Namespace
        Parsed command line arguments
    """
    from pathlib import Path
    
    # Load data if adata is a file path
    if isinstance(adata, str):
        if getattr(args, 'verbose', False):
            print(f"Loading data from {adata}...")
        adata = sc.read_h5ad(adata)
    
    # Parse k values
    k_values = [int(k.strip()) for k in args.k_values.split(',')]
    
    # Create output directory
    output_dir = Path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*70)
    print("Vector Field Quality Evaluation")
    print("="*70)
    
    # Run evaluation
    results = evaluate_vector_fields(
        adata, 
        output_dir=str(output_dir),
        k_values=k_values,
        test_size=args.test_size,
        random_state=args.random_state,
        dpi=args.dpi,
        verbose=args.verbose
    )
    
    # Save summary to text file
    summary_file = output_dir / 'evaluation_summary.txt'
    save_summary(results, summary_file)
    
    print(f"\nEvaluation completed. Results saved to: {output_dir}")
    
    return None


def compute_gradient_pca(X, U, P, reg=1e-8):
    """
    Estimate PCA space gradient using diffusion probability weights.
    
    Consistent with the corrected Stage2 vector field computation.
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
    Estimate 2D space gradient using inverse distance weights.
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
    """Compute angle between two vectors (radians), handling zero vectors."""
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-10 or n2 < 1e-10:
        return np.nan
    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
    return np.arccos(cos_angle)


def compute_r2(y_true, y_pred, weights=None):
    """Compute weighted R²."""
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
    """Evaluate vector field sensitivity to neighbor count k."""
    n = Y.shape[0]
    vector_fields = {}
    
    for k in k_values:
        if space == 'pca':
            grad = compute_gradient_pca(Y, U, P)
        else:
            grad = compute_gradient_2d(Y, U, k=k)
        vector_fields[k] = -grad
    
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
    """Evaluate local linear fit R²."""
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
    """Evaluate vector field alignment with diffusion process."""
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
        
        weighted_dot = np.sum(p_ij * (dX @ b_unit))
        weighted_dist = np.sum(p_ij * np.linalg.norm(dX, axis=1))
        
        if weighted_dist > 1e-10:
            align = weighted_dot / weighted_dist
            align_values.append(align)
    
    return {
        'mean_align': np.mean(align_values) if align_values else np.nan,
        'align_values': np.array(align_values)
    }


def evaluate_cross_validation(X, U, b, space='pca', P=None, k=None, 
                              test_size=0.2, random_state=42):
    """Cross-validation: estimate on train set, validate on test set."""
    n_cells = X.shape[0]
    
    train_idx, test_idx = train_test_split(
        np.arange(n_cells), test_size=test_size, random_state=random_state
    )
    
    X_train = X[train_idx]
    U_train = U[train_idx]
    b_train_true = b[train_idx]
    
    X_test = X[test_idx]
    b_test_true = b[test_idx]
    
    # Estimate vector field on training set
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


def plot_results(results, output_dir, dpi=150):
    """Generate evaluation result plots."""
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. Angle distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    if 'angles_pca' in results:
        angles_pca = results['angles_pca'] * 180 / np.pi
        valid_angles = angles_pca[~np.isnan(angles_pca)]
        if len(valid_angles) > 0:
            axes[0].hist(valid_angles, bins=50, alpha=0.7, label='PCA space')
            axes[0].axvline(np.nanmean(angles_pca), color='r', linestyle='--', 
                          label=f'Mean: {np.nanmean(angles_pca):.1f} deg')
            axes[0].set_xlabel('Angle (degrees)')
            axes[0].set_ylabel('Count')
            axes[0].set_title('PCA Space: Vector Field vs Gradient')
            axes[0].legend()
    
    if 'angles_2d' in results:
        angles_2d = results['angles_2d'] * 180 / np.pi
        valid_angles = angles_2d[~np.isnan(angles_2d)]
        if len(valid_angles) > 0:
            axes[1].hist(valid_angles, bins=50, alpha=0.7, label='2D space', color='orange')
            axes[1].axvline(np.nanmean(angles_2d), color='r', linestyle='--', 
                          label=f'Mean: {np.nanmean(angles_2d):.1f} deg')
            axes[1].set_xlabel('Angle (degrees)')
            axes[1].set_ylabel('Count')
            axes[1].set_title('2D Space: Vector Field vs Gradient')
            axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'angle_distribution.png'), dpi=dpi)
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
        plt.savefig(os.path.join(output_dir, 'r2_comparison.png'), dpi=dpi)
        plt.close()
    
    # 3. Alignment distribution
    if 'align_pca' in results and len(results['align_pca']) > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(results['align_pca'], bins=50, alpha=0.7)
        ax.axvline(0, color='r', linestyle='--')
        ax.set_xlabel('Alignment Score')
        ax.set_ylabel('Count')
        ax.set_title('Vector Field - Diffusion Process Alignment')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'diffusion_alignment.png'), dpi=dpi)
        plt.close()


def save_summary(results, output_file):
    """Save evaluation summary to text file."""
    with open(output_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("Vector Field Quality Evaluation Summary\n")
        f.write("="*70 + "\n\n")
        
        f.write("[Self-consistency] Vector Field vs Potential Gradient\n")
        f.write("-"*50 + "\n")
        if 'self_consistency_pca' in results:
            r = results['self_consistency_pca']
            f.write(f"  PCA Space: Mean angle = {r['mean_angle_deg']:.2f} deg +/- {r['std_angle_deg']:.2f} deg\n")
        if 'self_consistency_2d' in results:
            r = results['self_consistency_2d']
            f.write(f"  2D Space:  Mean angle = {r['mean_angle_deg']:.2f} deg +/- {r['std_angle_deg']:.2f} deg\n")
        
        f.write("\n[Stability Analysis] Sensitivity to neighbor count k\n")
        f.write("-"*50 + "\n")
        if 'stability_pca' in results:
            r = results['stability_pca']
            f.write(f"  PCA Space: Mean angle std = {r['mean_angle_std']:.2f} deg, Magnitude CV = {r['mean_mag_cv']:.3f}\n")
        if 'stability_2d' in results:
            r = results['stability_2d']
            f.write(f"  2D Space:  Mean angle std = {r['mean_angle_std']:.2f} deg, Magnitude CV = {r['mean_mag_cv']:.3f}\n")
        
        f.write("\n[Local Fit Goodness] R² Statistics\n")
        f.write("-"*50 + "\n")
        if 'local_fit_pca' in results:
            r = results['local_fit_pca']
            f.write(f"  PCA Space: Mean R² = {r['mean_r2']:.4f}, Median R² = {r['median_r2']:.4f}\n")
        if 'local_fit_2d' in results:
            r = results['local_fit_2d']
            f.write(f"  2D Space:  Mean R² = {r['mean_r2']:.4f}, Median R² = {r['median_r2']:.4f}\n")
        
        f.write("\n[Diffusion Process Alignment]\n")
        f.write("-"*50 + "\n")
        if 'diffusion_alignment' in results:
            r = results['diffusion_alignment']
            f.write(f"  Mean alignment score = {r['mean_align']:.4f}\n")
        
        f.write("\n[Cross-validation]\n")
        f.write("-"*50 + "\n")
        if 'cv_pca' in results:
            r = results['cv_pca']
            f.write(f"  PCA Space: Mean angle diff = {r['mean_angle_diff']:.2f} deg\n")
        if 'cv_2d' in results:
            r = results['cv_2d']
            f.write(f"  2D Space:  Mean angle diff = {r['mean_angle_diff']:.2f} deg\n")
        
        f.write("\n" + "="*70 + "\n")


def evaluate_vector_fields(adata, output_dir='./vector_field_evaluation/', 
                           k_values=None, test_size=0.2, random_state=42,
                           dpi=150, verbose=False):
    """
    Main evaluation function: compare vector fields in PCA and 2D spaces.
    """
    if k_values is None:
        k_values = [5, 10, 15, 20, 25]
    
    # Extract data
    X_pca = adata.obsm['X_pca']
    U = adata.obs['potential'].values
    
    # Get vector fields
    # Convention: multi-dim uses bare key (vector_field), 2D reduced uses X_ prefix (X_vector_field)
    b_pca = adata.obsm.get('vector_field', adata.obsm.get('potentia_vector_field_pca'))
    if b_pca is None:
        print("Error: No PCA vector field found in adata.obsm['vector_field']")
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
    
    # 1. Self-consistency
    if verbose:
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
    if verbose:
        print("2. Computing stability analysis...")
    
    if P is not None:
        results['stability_pca'] = evaluate_stability(X_pca, U, k_values, space='pca', P=P)
    
    if Y_embed is not None and b_2d is not None:
        results['stability_2d'] = evaluate_stability(Y_embed, U, k_values, space='2d')
    
    # 3. Local fit goodness
    if verbose:
        print("3. Computing local fit goodness...")
    if P is not None:
        results['local_fit_pca'] = evaluate_local_fit(X_pca, U, P, space='pca')
    
    if Y_embed is not None and b_2d is not None:
        results['local_fit_2d'] = evaluate_local_fit(Y_embed, U, None, space='2d', k=15)
    
    # 4. Diffusion alignment
    if verbose:
        print("4. Computing diffusion alignment...")
    if P is not None:
        results['diffusion_alignment'] = evaluate_diffusion_alignment(X_pca, b_pca, P)
        if 'align_values' in results['diffusion_alignment']:
            results['align_pca'] = results['diffusion_alignment']['align_values']
    
    # 5. Cross-validation
    if verbose:
        print("5. Computing cross-validation...")
    results['cv_pca'] = evaluate_cross_validation(X_pca, U, b_pca, space='pca', P=P, k=15,
                                                  test_size=test_size, random_state=random_state)
    
    if Y_embed is not None and b_2d is not None:
        results['cv_2d'] = evaluate_cross_validation(Y_embed, U, b_2d, space='2d', k=15,
                                                     test_size=test_size, random_state=random_state)
    
    # Print summary
    print_summary(results)
    
    # Generate plots
    if verbose:
        print(f"\nGenerating plots in {output_dir}...")
    plot_results(results, output_dir, dpi=dpi)
    
    return results


def print_summary(results):
    """Print evaluation results summary."""
    print("\n" + "="*70)
    print("Vector Field Quality Evaluation Results")
    print("="*70)
    
    print("\n[Self-consistency] Vector Field vs Potential Gradient")
    print("-"*50)
    if 'self_consistency_pca' in results:
        r = results['self_consistency_pca']
        print(f"  PCA Space: Mean angle = {r['mean_angle_deg']:.2f} deg +/- {r['std_angle_deg']:.2f} deg")
    if 'self_consistency_2d' in results:
        r = results['self_consistency_2d']
        print(f"  2D Space:  Mean angle = {r['mean_angle_deg']:.2f} deg +/- {r['std_angle_deg']:.2f} deg")
    
    print("\n[Stability Analysis] Sensitivity to neighbor count k")
    print("-"*50)
    if 'stability_pca' in results:
        r = results['stability_pca']
        print(f"  PCA Space: Mean angle std = {r['mean_angle_std']:.2f} deg, Magnitude CV = {r['mean_mag_cv']:.3f}")
    if 'stability_2d' in results:
        r = results['stability_2d']
        print(f"  2D Space:  Mean angle std = {r['mean_angle_std']:.2f} deg, Magnitude CV = {r['mean_mag_cv']:.3f}")
    
    print("\n[Local Fit Goodness] R² Statistics")
    print("-"*50)
    if 'local_fit_pca' in results:
        r = results['local_fit_pca']
        print(f"  PCA Space: Mean R² = {r['mean_r2']:.4f}, Median R² = {r['median_r2']:.4f}")
    if 'local_fit_2d' in results:
        r = results['local_fit_2d']
        print(f"  2D Space:  Mean R² = {r['mean_r2']:.4f}, Median R² = {r['median_r2']:.4f}")
    
    print("\n[Diffusion Process Alignment]")
    print("-"*50)
    if 'diffusion_alignment' in results:
        r = results['diffusion_alignment']
        print(f"  Mean alignment score = {r['mean_align']:.4f}")
    
    print("\n[Cross-validation]")
    print("-"*50)
    if 'cv_pca' in results:
        r = results['cv_pca']
        print(f"  PCA Space: Mean angle diff = {r['mean_angle_diff']:.2f} deg")
    if 'cv_2d' in results:
        r = results['cv_2d']
        print(f"  2D Space:  Mean angle diff = {r['mean_angle_diff']:.2f} deg")
    
    print("\n" + "="*70)
