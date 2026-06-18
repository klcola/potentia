"""
Test data generators for Potentia unit tests.

This module provides functions to generate synthetic data with known
geometric structures and dynamical properties for testing the Potentia
algorithm.
"""

import numpy as np
import scipy.sparse as sp
from typing import Tuple, Optional
from sklearn.neighbors import kneighbors_graph


def make_sphere(
    n_cells: int = 1000,
    n_dim: int = 10,
    noise: float = 0.0,
    random_state: int = 42
) -> np.ndarray:
    """
    Generate points uniformly distributed on a unit sphere.

    Parameters
    ----------
    n_cells : int, default=1000
        Number of points to generate.
    n_dim : int, default=10
        Dimension of the ambient space.
    noise : float, default=0.0
        Standard deviation of Gaussian noise to add.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_cells, n_dim)
        Points on the unit sphere (plus optional noise).
    """
    rng = np.random.default_rng(random_state)
    X = rng.normal(size=(n_cells, n_dim))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    if noise > 0:
        X += rng.normal(scale=noise, size=X.shape)
    return X


def make_double_well(
    n_cells: int = 500,
    a: float = 1.0,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate points sampled from a double-well potential landscape.

    The potential function is U(x,y) = (x^2 - a)^2 + y^2.

    Parameters
    ----------
    n_cells : int, default=500
        Number of points to generate.
    a : float, default=1.0
        Parameter controlling the well separation.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_cells, 2)
        Coordinates of sampled points.
    U : np.ndarray, shape (n_cells,)
        Potential energy at each point.
    grad : np.ndarray, shape (n_cells, 2)
        Gradient of potential at each point (-grad points downhill).
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2, 2, size=(n_cells, 2))
    U = (X[:, 0]**2 - a)**2 + X[:, 1]**2
    grad = np.zeros_like(X)
    grad[:, 0] = 4 * X[:, 0] * (X[:, 0]**2 - a)
    grad[:, 1] = 2 * X[:, 1]
    return X, U, grad


def make_chain_graph(
    n_nodes: int = 100,
    k: int = 3
) -> sp.csr_matrix:
    """
    Generate a chain graph and construct its diffusion operator.

    Points are arranged linearly and connected to k nearest neighbors.
    The diffusion operator is P = D^{-1} * A, where A is the adjacency
    matrix and D is the degree matrix.

    Parameters
    ----------
    n_nodes : int, default=100
        Number of nodes in the graph.
    k : int, default=3
        Number of nearest neighbors for graph construction.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_nodes, n_nodes)
        Diffusion operator (Markov transition matrix).
    """
    X = np.linspace(0, 1, n_nodes).reshape(-1, 1)
    A = kneighbors_graph(X, n_neighbors=k, mode='connectivity', include_self=False)
    D = np.array(A.sum(axis=1)).flatten()
    D_inv = sp.diags(1.0 / D)
    P = D_inv @ A
    return P.tocsr()


def make_ring_graph(
    n_nodes: int = 100,
    k: int = 3
) -> sp.csr_matrix:
    """
    Generate a ring (circular) graph and construct its diffusion operator.

    Points are arranged on a circle and connected to k nearest neighbors.

    Parameters
    ----------
    n_nodes : int, default=100
        Number of nodes in the graph.
    k : int, default=3
        Number of nearest neighbors for graph construction.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_nodes, n_nodes)
        Diffusion operator (Markov transition matrix).
    """
    angles = np.linspace(0, 2*np.pi, n_nodes, endpoint=False)
    X = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    A = kneighbors_graph(X, n_neighbors=k, mode='connectivity', include_self=False)
    D = np.array(A.sum(axis=1)).flatten()
    D_inv = sp.diags(1.0 / D)
    P = D_inv @ A
    return P.tocsr()


def make_two_well_data(
    n_cells: int = 500,
    random_state: int = 42
) -> np.ndarray:
    """
    Generate two separated Gaussian clusters, simulating two cell types.

    Parameters
    ----------
    n_cells : int, default=500
        Total number of points (split equally between clusters).
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_cells, 2)
        Coordinates of sampled points.
    """
    rng = np.random.default_rng(random_state)
    n_per_cluster = n_cells // 2
    X1 = rng.normal(loc=[-2, -2], scale=0.5, size=(n_per_cluster, 2))
    X2 = rng.normal(loc=[2, 2], scale=0.5, size=(n_per_cluster, 2))
    X = np.vstack([X1, X2])
    return X


def make_varied_density_data(
    n_cells_dense: int = 500,
    n_cells_sparse: int = 100,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate data with varying local density.

    Creates one dense cluster and one sparse cluster, useful for testing
    adaptive bandwidth behavior.

    Parameters
    ----------
    n_cells_dense : int, default=500
        Number of points in the dense cluster.
    n_cells_sparse : int, default=100
        Number of points in the sparse cluster.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_cells_dense + n_cells_sparse, 2)
        Coordinates of sampled points.
    labels : np.ndarray
        Cluster labels (0 for dense, 1 for sparse).
    """
    rng = np.random.default_rng(random_state)

    # Dense cluster (small scale = points close together)
    X_dense = rng.normal(loc=[0, 0], scale=0.3, size=(n_cells_dense, 2))

    # Sparse cluster (large scale = points spread out)
    X_sparse = rng.normal(loc=[5, 5], scale=1.5, size=(n_cells_sparse, 2))

    X = np.vstack([X_dense, X_sparse])
    labels = np.concatenate([
        np.zeros(n_cells_dense, dtype=int),
        np.ones(n_cells_sparse, dtype=int)
    ])

    return X, labels


def make_swiss_roll(
    n_cells: int = 1000,
    noise: float = 0.1,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate Swiss roll manifold data.

    Parameters
    ----------
    n_cells : int, default=1000
        Number of points to generate.
    noise : float, default=0.1
        Standard deviation of Gaussian noise.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_cells, 3)
        3D coordinates of the Swiss roll.
    t : np.ndarray, shape (n_cells,)
        Intrinsic parameter (position along the roll).
    """
    rng = np.random.default_rng(random_state)
    t = 1.5 * np.pi * (1 + 2 * rng.uniform(0, 1, n_cells))
    height = rng.uniform(0, 1, n_cells)

    X = np.zeros((n_cells, 3))
    X[:, 0] = t * np.cos(t)
    X[:, 1] = height
    X[:, 2] = t * np.sin(t)

    if noise > 0:
        X += rng.normal(scale=noise, size=X.shape)

    # Standardize
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    return X, t


def make_diffusion_operator_from_data(
    X: np.ndarray,
    n_neighbors: int = 15,
    adaptive: bool = True
) -> sp.csr_matrix:
    """
    Construct a simple diffusion operator from data points.

    This is a simplified version for testing purposes, not the full
    adaptive bandwidth method used in Stage 1.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_features)
        Input data points.
    n_neighbors : int, default=15
        Number of neighbors for kNN graph.
    adaptive : bool, default=True
        If True, use adaptive kernel bandwidth.

    Returns
    -------
    P : scipy.sparse.csr_matrix
        Diffusion operator.
    """
    n_cells = X.shape[0]

    # Build kNN graph
    A = kneighbors_graph(X, n_neighbors=n_neighbors, mode='distance', include_self=False)

    if adaptive:
        # Use local scale (median distance to neighbors)
        # Get distances from the sparse matrix
        distances = A.data.reshape(n_cells, n_neighbors)
        local_scales = np.median(distances, axis=1, keepdims=True)
        local_scales = np.maximum(local_scales, 1e-8)  # Avoid division by zero
        # Broadcast correctly
        A.data = np.exp(-distances.flatten()**2 / (2 * np.repeat(local_scales.flatten(), n_neighbors)**2))
    else:
        # Use global scale
        sigma = np.median(A.data)
        A.data = np.exp(-A.data**2 / (2 * sigma**2))

    # Symmetrize
    A = (A + A.T) / 2

    # Row-normalize to get diffusion operator
    D = np.array(A.sum(axis=1)).flatten()
    D_inv = sp.diags(1.0 / np.maximum(D, 1e-12))
    P = D_inv @ A

    return P.tocsr()
