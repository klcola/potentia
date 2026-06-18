"""
Potentia plugin: Compute vector field in embedding space.

Two methods:
- reestimate: Re-estimate vector field from potential in embedding space.
- project: Project original vector field onto embedding space using local Jacobian.
"""

import numpy as np
import warnings
from sklearn.neighbors import NearestNeighbors
from pathlib import Path
import scanpy as sc


def setup_parser(parser):
    """
    Configure argument parser for the plugin.
    """
    parser.add_argument('input', help='Input h5ad file containing Potentia results (Stage1-3).')
    parser.add_argument('--output', help='Output h5ad file (if not specified, overwrites input).')
    parser.add_argument('--obsm-key', default='X_potentia',
                        help='Key in adata.obsm for embedding coordinates (default: X_potentia).')
    parser.add_argument('--method', choices=['reestimate', 'project'], default='reestimate',
                        help='Method to compute vector field in embedding space.')
    parser.add_argument('--use-stage1-neighbors', action='store_true', default=True,
                        help='Use Stage1 neighbor indices stored in adata.uns (default: True).')
    parser.add_argument('--no-use-stage1-neighbors', dest='use_stage1_neighbors', action='store_false',
                        help='Do not use Stage1 neighbors, recompute in embedding space.')
    parser.add_argument('--n-neighbors', type=int, default=30,
                        help='Number of neighbors for local fitting (if not using Stage1 neighbors).')
    parser.add_argument('--output-key', default='X_potentia_vector_field',
                        help='Key in adata.obsm to store the computed vector field.')
    parser.add_argument('--regularization', type=float, default=1e-5,
                        help='Regularization parameter for least squares.')
    parser.add_argument('--neighbor-weight', choices=['distance', 'transition'], default='transition',
                        help='Weighting scheme: transition probabilities from Stage1 or inverse distance.')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output.')


def run(adata, args):
    """
    Execute the plugin logic.

    Parameters
    ----------
    adata : AnnData
        AnnData object with Potentia results
    args : argparse.Namespace
        Parsed command line arguments
    """
    # Load data if adata is a file path
    if isinstance(adata, str):
        if getattr(args, 'verbose', False):
            print(f"Loading data from {adata}...")
        adata = sc.read_h5ad(adata)

    # --- Check required data ---
    # Get potential from multiple possible locations
    U = _get_potential(adata)
    if U is None:
        raise ValueError(
            "Potential not found. Checked locations:\n"
            "  - adata.obs['potential']\n"
            "  - adata.uns['potentia']['stage2']['U']\n"
            "  - adata.uns['potentia_stage2']['U']\n"
            "Please run Stage2 first."
        )

    if args.obsm_key not in adata.obsm:
        raise ValueError(f"Embedding key '{args.obsm_key}' not found in adata.obsm. "
                        f"Available keys: {list(adata.obsm.keys())}")

    Y = adata.obsm[args.obsm_key].astype(np.float64)
    U = U.astype(np.float64)
    n_cells, d = Y.shape

    if args.verbose:
        print(f"Embedding shape: {Y.shape}")
        print(f"Potential range: [{U.min():.3f}, {U.max():.3f}]")
        print(f"Method: {args.method}")

    # --- Get neighbor data ---
    neighbor_data = _get_neighbor_data(adata, Y, args)

    # --- Compute vector field according to method ---
    embed_vec_field = np.zeros((n_cells, d), dtype=np.float64)

    if args.method == 'reestimate':
        print(f"Computing vector field using reestimate method...")
        embed_vec_field = _reestimate_vector_field(Y, U, neighbor_data, args.regularization)
    elif args.method == 'project':
        print(f"Computing vector field using project method...")
        embed_vec_field = _project_vector_field(adata, Y, neighbor_data, args.regularization)

    # Check for NaN
    nan_count = np.isnan(embed_vec_field).sum()
    if nan_count > 0:
        warnings.warn(f"Found {nan_count} NaN values in vector field. Replacing with 0.")
        embed_vec_field = np.nan_to_num(embed_vec_field, nan=0.0)

    # --- Store results ---
    adata.obsm[args.output_key] = embed_vec_field

    if 'potentia' not in adata.uns:
        adata.uns['potentia'] = {}
    if 'vector_field_embedding' not in adata.uns['potentia']:
        adata.uns['potentia']['vector_field_embedding'] = {}

    adata.uns['potentia']['vector_field_embedding'][args.method] = {
        'obsm_key': args.obsm_key,
        'output_key': args.output_key,
        'parameters': {
            'use_stage1_neighbors': args.use_stage1_neighbors,
            'n_neighbors': args.n_neighbors if not args.use_stage1_neighbors else None,
            'regularization': args.regularization,
            'neighbor_weight': args.neighbor_weight
        }
    }

    # --- Save file ---
    output_file = args.output if args.output else args.input
    adata.write_h5ad(output_file)

    # Print summary
    vf_norms = np.linalg.norm(embed_vec_field, axis=1)
    print(f"Vector field in embedding space saved to {output_file}")
    print(f"  Key: {args.output_key}")
    print(f"  Shape: {embed_vec_field.shape}")
    print(f"  Mean norm: {np.mean(vf_norms):.4f}")
    print(f"  Max norm: {np.max(vf_norms):.4f}")


def _get_potential(adata):
    """
    Get potential from multiple possible storage locations.

    Checks in order:
    1. adata.obs['potential']
    2. adata.uns['potentia']['stage2']['U']
    3. adata.uns['potentia_stage2']['U']

    Returns
    -------
    U : np.ndarray or None
        Potential values, or None if not found.
    """
    # Try adata.obs['potential']
    if 'potential' in adata.obs.columns:
        return adata.obs['potential'].values

    # Try adata.uns['potentia']['stage2']['U']
    try:
        U = adata.uns['potentia']['stage2']['U']
        if U is not None:
            return np.array(U)
    except (KeyError, TypeError):
        pass

    # Try adata.uns['potentia_stage2']['U'] (CLI storage format)
    try:
        U = adata.uns['potentia_stage2']['U']
        if U is not None:
            return np.array(U)
    except (KeyError, TypeError):
        pass

    return None


def _get_vector_field(adata):
    """
    Get PCA-space vector field from multiple possible storage locations.

    Convention: multi-dimensional data uses bare key (vector_field),
                2D reduced data uses X_ prefix (X_vector_field).

    Checks in order:
    1. adata.obsm['vector_field']
    2. adata.uns['potentia']['stage2']['b']
    3. adata.uns['potentia_stage2']['b']

    Returns
    -------
    b : np.ndarray or None
        Vector field matrix, or None if not found.
    """
    # Try adata.obsm['vector_field']
    if 'vector_field' in adata.obsm:
        return adata.obsm['vector_field']

    # Try adata.uns['potentia']['stage2']['b']
    try:
        b = adata.uns['potentia']['stage2']['b']
        if b is not None:
            return np.array(b)
    except (KeyError, TypeError):
        pass

    # Try adata.uns['potentia_stage2']['b'] (CLI storage format)
    try:
        b = adata.uns['potentia_stage2']['b']
        if b is not None:
            return np.array(b)
    except (KeyError, TypeError):
        pass

    return None


def _get_neighbor_data(adata, Y, args):
    """
    Construct neighbor data for each cell: (neighbor_indices, weights).

    Returns
    -------
    neighbor_data : list of tuples
        Each tuple contains (neighbor_indices, weights) for a cell.
    """
    n_cells = Y.shape[0]
    P = None

    if args.use_stage1_neighbors:
        try:
            stage1 = adata.uns['potentia']['stage1']
            indices = stage1['indices']
            P = stage1.get('P', None)
            if P is None:
                warnings.warn("Stage1 transition matrix P not found; will use distance-based weights.")
                args.neighbor_weight = 'distance'
            if args.verbose:
                print(f"Using Stage1 neighbors with {indices.shape[1]} neighbors per cell")
        except KeyError:
            warnings.warn("Stage1 neighbor indices not found. Falling back to recomputing neighbors in embedding space.")
            args.use_stage1_neighbors = False
            args.neighbor_weight = 'distance'

    if not args.use_stage1_neighbors:
        # Recompute kNN in embedding space
        if args.verbose:
            print(f"Computing {args.n_neighbors} neighbors in embedding space...")
        nn = NearestNeighbors(n_neighbors=args.n_neighbors + 1, metric='euclidean')
        nn.fit(Y)
        distances, indices = nn.kneighbors(Y)
        indices = indices[:, 1:]  # exclude self
        distances = distances[:, 1:]

        # Use distance-based weights
        weights = 1.0 / (distances + 1e-8)
        weights = weights / np.sum(weights, axis=1, keepdims=True)

        neighbor_data = [(indices[i], weights[i]) for i in range(n_cells)]
        return neighbor_data

    # Use Stage1 neighbors
    indices = adata.uns['potentia']['stage1']['indices']

    if args.neighbor_weight == 'transition' and P is not None:
        # Use transition probabilities as weights
        neighbor_data = []
        for i in range(n_cells):
            row = P[i].tocoo()
            # Filter out self if present
            mask = row.col != i
            neigh = row.col[mask]
            w = row.data[mask]
            if len(neigh) == 0:
                neighbor_data.append((np.array([], dtype=int), np.array([], dtype=float)))
            else:
                # Ensure weights sum to 1 (P is row-stochastic)
                w_sum = np.sum(w)
                if w_sum > 0:
                    w = w / w_sum
                neighbor_data.append((neigh, w))
        return neighbor_data
    else:
        # Use Stage1 indices but compute distance weights in embedding space
        neighbor_data = []
        for i in range(n_cells):
            neigh = indices[i]
            diff = Y[neigh] - Y[i]
            dist = np.linalg.norm(diff, axis=1)
            w = 1.0 / (dist + 1e-8)
            w_sum = np.sum(w)
            if w_sum > 0:
                w = w / w_sum
            neighbor_data.append((neigh, w))
        return neighbor_data


def _reestimate_vector_field(Y, U, neighbor_data, reg):
    """
    Re-estimate vector field from potential in embedding space.

    The vector field is computed as: b ≈ -∇U

    For each cell i, we fit a local linear model:
        U_j - U_i ≈ gradient^T (Y_j - Y_i)

    using weighted least squares with neighbor weights.

    Parameters
    ----------
    Y : np.ndarray
        Embedding coordinates (n_cells, d)
    U : np.ndarray
        Potential values (n_cells,)
    neighbor_data : list
        List of (indices, weights) tuples for each cell
    reg : float
        Regularization parameter

    Returns
    -------
    embed_vec_field : np.ndarray
        Vector field in embedding space (n_cells, d)
    """
    n_cells, d = Y.shape
    embed_vec_field = np.zeros((n_cells, d), dtype=np.float64)

    for i in range(n_cells):
        neigh_idx, w = neighbor_data[i]
        K = len(neigh_idx)
        if K < d:
            continue

        Y_neigh = Y[neigh_idx]
        diff = Y_neigh - Y[i]  # (K, d)
        U_neigh = U[neigh_idx]
        delta_U = U_neigh - U[i]  # (K,)

        # Weighted least squares
        W = np.diag(w)
        A = diff
        ATA = A.T @ W @ A  # (d, d)
        ATb = A.T @ W @ delta_U  # (d,)
        ATA_reg = ATA + reg * np.eye(d)

        try:
            v = np.linalg.solve(ATA_reg, ATb)
        except np.linalg.LinAlgError:
            v = np.linalg.lstsq(ATA_reg, ATb, rcond=None)[0]

        embed_vec_field[i] = -v  # vector field = -∇U

    return embed_vec_field


def _project_vector_field(adata, Y, neighbor_data, reg):
    """
    Project original vector field onto embedding space using local Jacobian.

    For each cell i, we estimate the local Jacobian J_i such that:
        Y_j - Y_i ≈ J_i @ (X_j - X_i)

    where X is the PCA space. Then the projected vector field is:
        b_embed_i = J_i @ b_orig_i

    Parameters
    ----------
    adata : AnnData
        AnnData object with X_pca and vector_field
    Y : np.ndarray
        Embedding coordinates (n_cells, d)
    neighbor_data : list
        List of (indices, weights) tuples for each cell
    reg : float
        Regularization parameter

    Returns
    -------
    embed_vec_field : np.ndarray
        Vector field in embedding space (n_cells, d)
    """
    if 'X_pca' not in adata.obsm:
        raise ValueError("adata.obsm['X_pca'] required for projection method.")

    X = adata.obsm['X_pca'].astype(np.float64)
    D = X.shape[1]

    # Get vector field from multiple possible locations
    B_orig = _get_vector_field(adata)
    if B_orig is None:
        raise ValueError(
            "Vector field not found. Checked locations:\n"
            "  - adata.obsm['vector_field']\n"
            "  - adata.uns['potentia']['stage2']['b']\n"
            "  - adata.uns['potentia_stage2']['b']\n"
            "Run Stage2 with vector field estimation."
        )

    B_orig = B_orig.astype(np.float64)  # (n_cells, D)

    # Ensure B_orig is 2D
    if B_orig.ndim == 1:
        B_orig = B_orig.reshape(-1, 1)
        D = 1

    n_cells, d = Y.shape
    embed_vec_field = np.zeros((n_cells, d), dtype=np.float64)

    for i in range(n_cells):
        neigh_idx, w = neighbor_data[i]
        K = len(neigh_idx)
        if K < max(d, D):
            continue

        Y_neigh = Y[neigh_idx]
        X_neigh = X[neigh_idx]
        Y_diff = Y_neigh - Y[i]  # (K, d)
        X_diff = X_neigh - X[i]  # (K, D)

        W = np.diag(w)

        # Solve for Jacobian J (d x D) such that Y_diff ≈ X_diff @ J.T
        # Normal equations: (X_diff^T W X_diff) J^T = X_diff^T W Y_diff
        XWX = X_diff.T @ W @ X_diff  # (D, D)
        XWY = X_diff.T @ W @ Y_diff  # (D, d)
        XWX_reg = XWX + reg * np.eye(D)

        try:
            JT = np.linalg.solve(XWX_reg, XWY)  # (D, d)
            J = JT.T  # (d, D)
        except np.linalg.LinAlgError:
            JT = np.linalg.lstsq(XWX_reg, XWY, rcond=None)[0]
            J = JT.T

        embed_vec_field[i] = J @ B_orig[i]  # (d,)

    return embed_vec_field
