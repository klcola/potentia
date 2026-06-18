# Potentia API Documentation

**Version:** 0.1.0

Potentia is a computational framework for inferring cell state dynamics from single-cell transcriptomics via spectral decomposition. It reconstructs dynamic evolution processes from static gene expression data through three algorithmic stages.

---

## Table of Contents

1. [Main API](#main-api)
2. [Core Modules](#core-modules)
   - [Stage 1: Graph Construction](#stage-1-graph-construction)
   - [Stage 2: Spectral Decomposition](#stage-2-spectral-decomposition)
   - [Stage 3: Embedding Methods](#stage-3-embedding-methods)
   - [Hybrid Orchestrator](#hybrid-orchestrator)
3. [Integration API](#integration-api)
4. [Plugin System](#plugin-system)
5. [Command Line Interface](#command-line-interface)
6. [Data Structures](#data-structures)
7. [Utility Functions](#utility-functions)
8. [Mathematical Summary](#mathematical-summary)

---

## Main API

### `potentia.potentia()`

The primary entry point for running the Potentia algorithm on an AnnData object.

```python
potentia.potentia(
    adata,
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
    **kwargs
) -> Optional[AnnData]
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `adata` | AnnData | required | Annotated data object with `X_pca` in `obsm` |
| `n_neighbors` | int | 30 | Number of neighbors for graph construction |
| `n_slow_features` | int | 10 | Number of slow features to extract (cell identity) |
| `n_spectral_decomposition_features` | int | 21 | Total spectral features to compute |
| `diffusion_time` | int | 10 | Time horizon for predictive filtering |
| `n_landmarks` | int | 5000 | Number of landmarks for Landmark MDS |
| `embedding_method` | str | 'proj_mds' | Embedding method: 'original', 'proj_mds', or 'proj_kernel' |
| `kernel_mode` | str | 'angular' | Kernel mode for proj_kernel: 'angular' or 'projective' |
| `kernel_sigma` | float | 0.5 | Bandwidth parameter for projective kernel |
| `radial_mode` | str | 'log' | Radial coordinate mode: 'log', 'raw', or 'log_squared' |
| `radial_scale` | float | 1.0 | Scaling factor for radial coordinate |
| `use_gpu` | bool | True | Use GPU acceleration for kNN search |
| `copy` | bool | False | Return a copy instead of modifying in place |

**Returns:**

- If `copy=True`: Returns a copy of `adata` with results
- If `copy=False`: Returns `None`, modifies `adata` in place

**Raises:**

- `ValueError`: If `X_pca` not found in `adata.obsm`

**Example:**

```python
import scanpy as sc
import potentia

# Load and preprocess data
adata = sc.read_h5ad('data.h5ad')
sc.pp.pca(adata, n_comps=50)

# Run Potentia with default settings
potentia.potentia(adata, n_neighbors=30, n_slow_features=10)

# Run with proj_kernel method and custom radial mode
potentia.potentia(
    adata, 
    embedding_method='proj_kernel',
    kernel_mode='projective',
    radial_mode='log_squared',
    radial_scale=0.2
)

# Access results
embedding = adata.obsm['X_potentia']
potential = adata.obs['potential']
vector_field = adata.obsm['vector_field']  # Vector field in PCA space (multi-dimensional)
```

**Note:** The Python API stores the vector field in PCA space as `adata.obsm['vector_field']`. The 2D embedding-space vector field (`adata.obsm['X_vector_field']`) is only computed by the CLI Stage 3, not the Python API.
```

**Result Storage:**

| Location | Key | Description |
|----------|-----|-------------|
| `adata.obsm` | `X_potentia` | 2D embedding coordinates |
| `adata.obsm` | `X_phi` | Right eigenvectors |
| `adata.obsm` | `X_psi` | Left eigenvectors |
| `adata.obsm` | `X_slow` | Slow features (cell identity) |
| `adata.obsm` | `X_fast` | Fast features (cell state) |
| `adata.obsm` | `X_u_pca` | PCA of direction cosines u (proj_kernel angular only) |
| `adata.obsm` | `vector_field` | Vector field in PCA space (multi-dimensional) |
| `adata.obsm` | `X_vector_field` | Vector field in 2D embedding space (CLI Stage 3 only) |
| `adata.obs` | `potential` | Potential function U |
| `adata.obs` | `vf_magnitude_2d` | 2D vector field magnitude |
| `adata.uns['potentia']` | Various | Complete spectral and graph results |

---

## Core Modules

### Stage 1: Graph Construction

#### `GraphBuilder`

Builds adaptive multi-scale topological graph for the Potentia algorithm.

```python
from potentia.core import GraphBuilder

builder = GraphBuilder(
    n_neighbors: int = 30,
    metric: str = 'euclidean',
    use_gpu: bool = True,
    random_state: int = 42
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_neighbors` | int | 30 | Number of neighbors for kNN graph |
| `metric` | str | 'euclidean' | Distance metric ('euclidean' or 'cosine') |
| `use_gpu` | bool | True | Use GPU acceleration via FAISS |
| `random_state` | int | 42 | Random seed for reproducibility |

**Methods:**

##### `build_diffusion_operator()`

```python
P, distances, indices = builder.build_diffusion_operator(X)
```

Build the diffusion operator through adaptive multi-scale graph construction.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `X` | np.ndarray | Input data matrix (n_cells, n_features), typically PCA coordinates |

**Returns:**

| Return | Type | Description |
|--------|------|-------------|
| `P` | scipy.sparse.csr_matrix | Diffusion operator (Markov transition matrix) |
| `distances` | np.ndarray | Distances to k-nearest neighbors (n_cells, n_neighbors) |
| `indices` | np.ndarray | Indices of k-nearest neighbors (n_cells, n_neighbors) |

**Attributes (after fitting):**

| Attribute | Type | Description |
|-----------|------|-------------|
| `rho_` | np.ndarray | Distance to k-th nearest neighbor (local density) |
| `sigmas_` | np.ndarray | Adaptive bandwidth parameters |
| `distances_` | np.ndarray | Stored distance matrix |
| `indices_` | np.ndarray | Stored neighbor indices |
| `S_` | scipy.sparse.csr_matrix | Symmetric affinity matrix S = (A + A^T) / 2 |
| `P_` | scipy.sparse.csr_matrix | Diffusion operator P = D^{-1} S |

##### `get_affinity_matrix()`

```python
S = builder.get_affinity_matrix()
```

Get the symmetric affinity matrix S.

**Returns:**

| Return | Type | Description |
|--------|------|-------------|
| `S` | scipy.sparse.csr_matrix or None | Symmetric affinity matrix S = (A + A^T) / 2. Returns None if `build_diffusion_operator` has not been called. |

##### `get_diffusion_operator()`

```python
P = builder.get_diffusion_operator()
```

Get the diffusion operator P.

**Returns:**

| Return | Type | Description |
|--------|------|-------------|
| `P` | scipy.sparse.csr_matrix or None | Diffusion operator P = D^{-1}S. Returns None if `build_diffusion_operator` has not been called. |

##### `validate_graph_construction()`

```python
metrics = builder.validate_graph_construction(P, n_cells)
```

Validate the constructed diffusion operator.

**Returns:** Dictionary with validation metrics:
- `row_stochastic_error`: Max deviation from row sums of 1
- `is_row_stochastic`: Boolean validation
- `sparsity`: Fraction of zero elements
- `nnz_per_row`: Average non-zeros per row
- `isolated_nodes`: Count of nodes with no neighbors
- `largest_eigenvalue`: Should be approximately 1
- `spectral_gap`: Gap between first and second eigenvalue

##### `get_graph_info()`

```python
info = builder.get_graph_info()
```

Returns dictionary with `n_neighbors`, `metric`, `use_gpu`, `rho`, `sigmas`.

#### `build_diffusion_operator()` (Convenience Function)

```python
from potentia.core import build_diffusion_operator

P, distances, indices = build_diffusion_operator(
    X,
    n_neighbors=30,
    metric='euclidean',
    use_gpu=True,
    random_state=42
)
```

---

### Stage 2: Spectral Decomposition

#### `SpectralDynamicsExtractor`

Extracts spectral dynamics information from the diffusion operator.

```python
from potentia.core import SpectralDynamicsExtractor

extractor = SpectralDynamicsExtractor(
    n_slow_features: int = 10,
    n_spectral_decomposition_features: int = 21,
    tol: float = 1e-8,
    maxiter: int = 2000,
    random_state: int = 42,
    eigenvector_sign_fix: bool = True,
    right_sign_method: Literal['max_abs', 'reference', 'none'] = 'max_abs',
    left_sign_method: Literal['max_abs', 'reference', 'stationary', 'none'] = 'stationary'
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_slow_features` | int | 10 | Number of slow features (cell identity) |
| `n_spectral_decomposition_features` | int | 21 | Total spectral features to compute |
| `tol` | float | 1e-8 | Tolerance for eigenvalue solver |
| `maxiter` | int | 2000 | Maximum iterations for solver |
| `random_state` | int | 42 | Random seed |
| `eigenvector_sign_fix` | bool | True | Apply sign convention to eigenvectors |
| `right_sign_method` | str | 'max_abs' | Method for right eigenvector signs |
| `left_sign_method` | str | 'stationary' | Method for left eigenvector signs |

**Methods:**

##### `extract_spectral_dynamics()`

```python
results = extractor.extract_spectral_dynamics(P, X_pca=None)
```

Extract spectral dynamics from diffusion operator.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `P` | scipy.sparse.csr_matrix | Diffusion operator from Stage 1 (row-stochastic) |
| `X_pca` | np.ndarray, optional | PCA coordinates for vector field estimation |

**Returns:** Dictionary containing:

| Key | Type | Description |
|-----|------|-------------|
| `eigvals` | np.ndarray | Eigenvalues sorted descending |
| `eigvecs_right` | np.ndarray | Right eigenvectors φ_k (columns) |
| `eigvecs_left` | np.ndarray | Left eigenvectors ψ_k (columns) |
| `pi` | np.ndarray | Stationary distribution |
| `U` | np.ndarray | Potential landscape (-log(π)) |
| `b` | np.ndarray | Vector field estimate in PCA space |
| `time_scales` | np.ndarray | Characteristic time scales τ_k |
| `n_slow_features` | int | Number of slow features |
| `validation_metrics` | dict | Validation metrics |

**Vector Field Computation (Updated):**

The vector field `b ≈ -∇U` is computed using:
- Transition probabilities `P_ij` as weights (not distance inverse)
- Minimum neighbor threshold: 2 (not PCA dimension)
- Weighted least squares with regularization

##### `get_slow_features()`

```python
slow_features = extractor.get_slow_features()
```

Returns slow feature matrix (columns 1 to n_slow_features of right eigenvectors).

##### `get_fast_features()`

```python
fast_features = extractor.get_fast_features()
```

Returns fast feature matrix (columns after n_slow_features).

**Mathematical Foundation:**

- Right eigenvectors: `P φ_k = λ_k φ_k`
- Left eigenvectors: `ψ_k^T P = λ_k ψ_k^T`
- Stationary distribution: `π = ψ_0` (normalized to sum to 1)
- Potential: `U = -log(π)`
- Time scale: `τ_k = -1 / log(λ_k)`

#### `extract_spectral_dynamics()` (Convenience Function)

```python
from potentia.core import extract_spectral_dynamics

results = extract_spectral_dynamics(
    P,
    n_slow_features=10,
    n_spectral_decomposition_features=21,
    X_pca=None,
    random_state=42
)
```

---

### Stage 3: Embedding Methods

#### Base Class: `Stage3Embedding`

Abstract base class for all embedding methods.

```python
from potentia.core import Stage3Embedding

class Stage3Embedding(ABC):
    def __init__(
        self,
        embedding_dim: int = 2,
        diffusion_time: int = 10,
        n_landmarks: int = 5000,
        random_state: int = 42
    )
    
    @abstractmethod
    def compute_embedding(self, spectral_results: Dict) -> np.ndarray:
        """Compute low-dimensional embedding from spectral results."""
        pass
```

**Methods:**

- `compute_embedding(spectral_results)`: Abstract method to implement
- `get_landmarks()`: Return indices of selected landmarks

#### `OriginalEmbedding`

Original spectral potential distance embedding using Landmark MDS.

```python
from potentia.core import OriginalEmbedding

embedder = OriginalEmbedding(
    embedding_dim: int = 2,
    diffusion_time: int = 10,
    n_landmarks: int = 5000,
    random_state: int = 42,
    distance_transform: Optional[str] = 'sqrt',
    use_signed_log: bool = False,
    eigenvector_type: str = 'right'
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embedding_dim` | int | 2 | Output embedding dimension |
| `diffusion_time` | int | 10 | Time horizon for predictive filtering |
| `n_landmarks` | int | 5000 | Number of landmarks |
| `random_state` | int | 42 | Random seed |
| `distance_transform` | str | 'sqrt' | Transform: 'sqrt', 'log1p', or None |
| `use_signed_log` | bool | False | Use signed logarithmic transformation |
| `eigenvector_type` | str | 'right' | Use 'right' or 'left' eigenvectors |

**Distance Formula:**

```
D_sp²(i,j) = Σ_k [log(√w_k × |φ_k(i)| + ε) - log(√w_k × |φ_k(j)| + ε)]²

where w_k = λ_k^t / (1 - λ_k) is the predictive weight
```

#### `ProjectiveMDS`

Projective Landmark MDS embedding using left eigenvectors.

```python
from potentia.core import ProjectiveMDS

embedder = ProjectiveMDS(
    embedding_dim: int = 2,
    diffusion_time: int = 10,
    n_landmarks: int = 5000,
    random_state: int = 42,
    epsilon: float = 1e-8
)
```

**Mathematical Foundation:**

For each cell i:
- `η_i = (√λ_1^t ψ_1(i), ..., √λ_M^t ψ_M(i))` : weighted left eigenvector
- `r_i = ||η_i||` : radial magnitude
- `ρ_i = log(r_i + ε)` : log radial coordinate
- `u_i = η_i / r_i` : unit direction vector

**Projective Distance:**

```
D_proj(i,j) = √(ρ_i² + ρ_j² - 2ρ_i ρ_j |u_i · u_j|)
```

This distance properly handles sign ambiguity by identifying opposite directions.

#### `ProjectiveKernel`

Projective kernel spectral embedding using left eigenvectors. Creates a "star" visualization where cells with similar identity lie on the same ray.

```python
from potentia.core import ProjectiveKernel

embedder = ProjectiveKernel(
    embedding_dim: int = 2,
    diffusion_time: int = 10,
    n_landmarks: int = 5000,
    random_state: int = 42,
    kernel_sigma: float = 0.5,
    kernel_mode: Literal['angular', 'projective'] = 'angular',
    radial_mode: Literal['log', 'raw', 'log_squared'] = 'log',
    radial_scale: float = 1.0,
    epsilon: float = 1e-8
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `kernel_sigma` | float | 0.5 | Bandwidth for projective kernel |
| `kernel_mode` | str | 'angular' | Kernel mode: 'angular' or 'projective' |
| `radial_mode` | str | 'log' | Radial coordinate mode |
| `radial_scale` | float | 1.0 | Scaling factor for radial coordinate |
| `epsilon` | float | 1e-8 | Numerical stability constant |

**Kernel Modes:**

- **`angular`**: `W_ij = exp(-(1 - |u_i · u_j|) / σ²)` - Only depends on direction cosine
- **`projective`**: `W_ij = exp(-D_proj² / σ²)` where `D_proj² = r_i² + r_j² - 2 r_i r_j |u_i · u_j|` - Uses full projective distance squared

**Radial Modes:**

| Mode | Formula | Description |
|------|---------|-------------|
| `log` | ρ = log(r + ε) | Logarithmic radial, compresses dynamic range (default) |
| `raw` | r | Raw radial magnitude, may cause extreme points |
| `log_squared` | ρ² | Square of log radial, amplifies differences |

**Computed Attributes (after `compute_embedding`):**

| Attribute | Type | Description |
|-----------|------|-------------|
| `eta_` | np.ndarray (n_cells, n_slow) | Weighted left eigenvector representation |
| `r_` | np.ndarray (n_cells,) | Radial magnitude ‖η_i‖ |
| `rho_` | np.ndarray (n_cells,) | Log radial coordinate log(r + ε) |
| `u_` | np.ndarray (n_cells, n_slow) | Direction cosines η_i / r_i |
| `u_pca_` | np.ndarray (n_cells, embedding_dim) or None | PCA of direction cosines u (angular kernel_mode only); None for projective mode |
| `theta_` | np.ndarray (n_cells,) | Angular coordinates (final) |
| `landmarks_` | np.ndarray or None | Indices of landmarks (if used)

**Example:**

```python
# Use log_squared mode with scaling for enhanced separation
embedder = ProjectiveKernel(
    kernel_mode='projective',
    radial_mode='log_squared',
    radial_scale=0.2  # Scale down if range too large
)
embedding = embedder.compute_embedding(spectral_results)
```

#### `get_embedding_method()` (Factory Function)

```python
from potentia.core import get_embedding_method

embedder = get_embedding_method(
    method: str,  # 'original', 'proj_mds', or 'proj_kernel'
    **kwargs
)
```

---

### Hybrid Orchestrator

#### `HybridPotentia`

Main orchestrator coordinating all three stages of the Potentia algorithm.

```python
from potentia.core import HybridPotentia

runner = HybridPotentia(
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
)
```

**Methods:**

##### `run()`

```python
results = runner.run(X, **params)
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `X` | np.ndarray | Input data (n_cells, n_features), typically PCA coordinates |
| `**params` | dict | Override parameters (n_neighbors, n_slow_features, etc.) |

**Returns:** Dictionary containing:

| Key | Type | Description |
|-----|------|-------------|
| `embedding` | np.ndarray | Low-dimensional embedding (n_cells, embedding_dim) |
| `spectral_results` | dict | Stage 2 results |
| `graph_info` | dict | Stage 1 results (P, distances, indices, rho, sigmas) |
| `params` | dict | Parameters used |

**Properties:**

- `stage1`: Return Stage 1 instance (GraphBuilder)
- `stage2`: Return Stage 2 instance (SpectralDynamicsExtractor)
- `stage3`: Return Stage 3 instance (Stage3Embedding)

#### `MemoryManager`

Utility class for memory management.

```python
from potentia.core import MemoryManager

mem_info = MemoryManager.check_memory_requirements(n_cells, n_features)
```

**Returns:** Dictionary with:
- `estimated_memory_gb`: Estimated memory needed
- `available_memory_gb`: Available system memory
- `feasible`: Boolean indicating if sufficient memory

---

## Integration API

### Scanpy Integration

#### `ScanpyDataPreprocessor`

```python
from potentia.core import ScanpyDataPreprocessor

preprocessor = ScanpyDataPreprocessor()
preprocessor.preprocess(adata, **kwargs)
```

**Default Parameters:**

| Parameter | Default |
|-----------|---------|
| `min_genes` | 200 |
| `min_cells` | 3 |
| `target_sum` | 10000 |
| `n_top_genes` | 2000 |
| `n_pcs` | 50 |

#### `potentia_embedding()`

```python
from potentia.integration import potentia_embedding

potentia_embedding(adata, basis='potentia', color=None, **kwargs)
```

Plot Potentia embedding (wrapper around `sc.pl.embedding`).

#### `get_pca_variance()`

```python
from potentia.integration import get_pca_variance

variance = get_pca_variance(adata)
```

Get PCA variance explained.

---

## Plugin System

### Plugin Management Functions

```python
from potentia.plugins import (
    get_available_plugins,
    load_plugin,
    validate_plugin,
    get_plugin_info
)
```

#### `get_available_plugins()`

```python
plugins = get_available_plugins()
# Returns: ['embedding', 'plot_dynamics', 'vector_field', 'vector_field_evaluation']
```

#### `load_plugin()`

```python
plugin = load_plugin('vector_field_evaluation')
```

Load a plugin by name. Raises `ImportError` if not found.

#### `validate_plugin()`

```python
is_valid = validate_plugin(plugin_module)
```

Validate plugin has required `setup_parser` and `run` functions. Note: validation is not automatic during plugin discovery — it is called only when the CLI invokes a plugin.

#### `get_plugin_info()`

```python
info = get_plugin_info('embedding')
# Returns: {'name': 'embedding', 'loaded': True, 'description': '...'}
```

---

### Plugin: `embedding`

Visualization of Potentia embeddings.

**Usage:**

```bash
potentia plugin embedding input.h5ad --color celltype --save plot.png
```

**Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `input` | required | Input AnnData file |
| `--obsm-key` | X_potentia | Key for embedding coordinates |
| `--color` | required | obs column or gene name for coloring |
| `--color-type` | categorical | 'categorical', 'continuous', or 'auto' |
| `--save` | required | Output file path |
| `--figsize` | 10,8 | Figure size (width,height) |
| `--point-size` | 5 | Point size |
| `--alpha` | 0.7 | Point transparency |
| `--colormap` | tab20 | Colormap name |
| `--title` | None | Custom plot title |
| `--dpi` | 300 | Output DPI |
| `--max-categories` | 20 | Maximum categories to display |

**Programmatic Usage:**

```python
from potentia.plugins import load_plugin
import scanpy as sc

adata = sc.read_h5ad('results.h5ad')
plugin = load_plugin('embedding')

# Plugin has setup_parser() and run(adata, args) functions
```

---

### Plugin: `vector_field`

Compute vector field in embedding space.

**Usage:**

```bash
potentia plugin vector_field input.h5ad --method project --output-key X_vector_field_proj
```

**Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `input` | required | Input AnnData file |
| `--output` | None | Output file (default: overwrite input) |
| `--obsm-key` | X_potentia | Key for embedding coordinates |
| `--method` | reestimate | 'reestimate' or 'project' |
| `--use-stage1-neighbors` | True | Use Stage1 neighbor indices |
| `--n-neighbors` | 30 | Neighbors if not using Stage1 |
| `--output-key` | X_potentia_vector_field | Key for output vector field |
| `--regularization` | 1e-5 | Regularization for least squares |
| `--neighbor-weight` | transition | 'transition' or 'distance' |

**Methods:**

1. **reestimate**: Re-estimate vector field from potential gradient in embedding space
   - `b ≈ -∇U` computed via weighted least squares

2. **project**: Project original vector field onto embedding space via local Jacobian
   - `b_embed = J @ b_pca`

---

### Plugin: `plot_dynamics`

Publication-quality visualization combining scatter, arrows, streamlines, contours, and heatmaps.

**Usage:**

```bash
potentia plugin plot_dynamics input.h5ad --output dynamics.png --elements scatter arrows stream
```

**Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `input` | required | Input AnnData file |
| `--output` | required | Output image file |
| `--obsm-key` | X_potentia_original | Embedding key (must be 2D) |
| `--vectorfield-key` | X_potentia_vector_field | Vector field key |
| `--potential-key` | potential | Potential column in obs |
| `--color` | None | Color variable |
| `--subsample` | 0 | Subsample cells (0 = all) |
| `--elements` | scatter | Elements: scatter, arrows, stream, contours, heatmap |

**Figure Settings:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--figsize` | 8 6 | Figure size (width height) |
| `--dpi` | 300 | Output resolution |
| `--title` | '' | Plot title |
| `--save-format` | png | Output format (png, pdf, svg) |

**Arrow Parameters:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--arrow-scale` | None | Arrow length scaling |
| `--arrow-auto-scale` | True | Auto-determine scale |
| `--arrow-width` | 0.005 | Arrow shaft width |
| `--arrow-color` | black | Arrow color or 'magnitude' |
| `--arrow-subsample` | 2000 | Number of arrows |
| `--arrow-max-length-ratio` | 0.05 | Max arrow length ratio |

**Streamline Parameters:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--stream-density` | 1.5 | Streamline density |
| `--stream-linewidth` | 1.0 | Line width |
| `--stream-color` | blue | Color or 'magnitude' |
| `--stream-arrowsize` | 1.0 | Arrow size on streamlines |
| `--stream-grid-res` | 100 | Grid resolution |

**Contour Parameters:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--contour-levels` | 15 | Number of contour levels |
| `--contour-colormap` | plasma | Colormap |
| `--contour-linewidths` | 1.0 | Line width |
| `--contour-alpha` | 0.7 | Transparency |
| `--contour-fill` | False | Use filled contours |
| `--contour-grid-res` | 100 | Grid resolution |

**Heatmap Parameters:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--heatmap-colormap` | coolwarm | Colormap |
| `--heatmap-alpha` | 0.6 | Transparency |
| `--heatmap-grid-res` | 100 | Grid resolution |
| `--heatmap-field` | potential | Field: 'potential' or 'vector_magnitude' |

---

### Plugin: `vector_field_evaluation`

Comprehensive evaluation of vector field quality, comparing PCA space and 2D embedding space vector fields.

**Usage:**

```bash
potentia plugin vector_field_evaluation input.h5ad --output-dir ./evaluation/
```

**Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `input` | required | Input AnnData file with Stage 2/3 results |
| `--output-dir` | ./vector_field_evaluation/ | Output directory for results |
| `--k-values` | 5,10,15,20,25 | Comma-separated k values for stability analysis |
| `--test-size` | 0.2 | Test set size for cross-validation |
| `--random-state` | 42 | Random seed for reproducibility |
| `--dpi` | 150 | DPI for output figures |
| `--verbose, -v` | False | Verbose output |

**Evaluation Metrics:**

| Metric | Description |
|--------|-------------|
| **Self-consistency** | Angle between vector field and potential gradient (should be small) |
| **Stability** | Sensitivity to neighbor count k (should be stable across k) |
| **Local fit R²** | Goodness of local linear fit (higher is better) |
| **Diffusion alignment** | Alignment with diffusion process transitions |
| **Cross-validation** | Prediction error on held-out test set |

**Output Files:**

| File | Description |
|------|-------------|
| `angle_distribution.png` | Histogram of vector field vs gradient angles |
| `r2_comparison.png` | Box plot comparing R² between PCA and 2D space |
| `diffusion_alignment.png` | Distribution of alignment scores |
| `evaluation_summary.txt` | Text summary of all metrics |

**Programmatic Usage:**

```python
from potentia.plugins import load_plugin
import argparse

plugin = load_plugin('vector_field_evaluation')
args = argparse.Namespace(
    input='results.h5ad',
    output_dir='./evaluation/',
    k_values='5,10,15,20,25',
    test_size=0.2,
    random_state=42,
    dpi=150,
    verbose=True
)
plugin.run(adata, args)
```

---

## Command Line Interface

### Main Commands

```bash
# Run individual stages
potentia stage1 input.h5ad --output stage1.h5ad --preprocess
potentia stage2 stage1.h5ad --output stage2.h5ad
potentia stage3-spectral stage2.h5ad --output results.h5ad
potentia stage3-proj-mds stage2.h5ad --output results.h5ad
potentia stage3-proj-kernel stage2.h5ad --output results.h5ad

# Run plugins
potentia plugin embedding results.h5ad --color celltype --save plot.png
potentia plugin vector_field results.h5ad --method project
potentia plugin plot_dynamics results.h5ad --output dynamics.png
potentia plugin vector_field_evaluation results.h5ad --output-dir ./evaluation/
```

### Stage 1 Command

```bash
potentia stage1 input.h5ad --output stage1.h5ad [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--output, -o` | required | Output file |
| `--preprocess` | False | Run preprocessing |
| `--n-pcs` | 50 | PCA components |
| `--n-top-genes` | 2000 | Highly variable genes |
| `--n-neighbors` | 30 | kNN neighbors |
| `--no-gpu` | False | Disable GPU |
| `--force, -f` | False | Overwrite existing |

### Stage 2 Command

```bash
potentia stage2 stage1.h5ad --output stage2.h5ad [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--output, -o` | required | Output file |
| `--n-slow-features` | 10 | Slow features |
| `--n-spectral-features` | 21 | Total spectral features |
| `--force, -f` | False | Overwrite existing |

### Stage 3 Commands

```bash
potentia stage3-spectral input.h5ad --output results.h5ad [OPTIONS]
potentia stage3-proj-mds input.h5ad --output results.h5ad [OPTIONS]
potentia stage3-proj-kernel input.h5ad --output results.h5ad [OPTIONS]
```

**Known Issue:** Stage 3 CLI reads spectral results from the legacy format (`adata.uns['potentia_stage2']`) only, not the new format (`adata.uns['potentia']['stage2']`). If Stage 2 was run via the Python API (which uses the new format), Stage 3 CLI will fail to find the eigenvalues. Workaround: run both Stage 2 and Stage 3 via the same entry point (both CLI or both Python API).

**Common Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--output, -o` | required | Output file |
| `--diffusion-time` | 10 | Diffusion time |
| `--n-landmarks` | 5000 | Landmarks for MDS |
| `--force, -f` | False | Overwrite existing |

**stage3-proj-kernel Specific Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--kernel-mode` | angular | Kernel mode: 'angular' or 'projective' |
| `--kernel-sigma` | 0.5 | Kernel bandwidth parameter |
| `--radial-mode` | log | Radial mode: 'log', 'raw', or 'log_squared' |
| `--radial-scale` | 1.0 | Radial coordinate scaling factor |

---

## Data Structures

### AnnData Storage Convention

| Location | Key | Type | Description |
|----------|-----|------|-------------|
| `adata.obsm` | `X_pca` | (n_cells, n_pcs) | PCA coordinates (input) |
| `adata.obsm` | `X_potentia` | (n_cells, 2) | Potentia embedding |
| `adata.obsm` | `X_phi` | (n_cells, n_eig) | Right eigenvectors |
| `adata.obsm` | `X_psi` | (n_cells, n_eig) | Left eigenvectors |
| `adata.obsm` | `X_slow` | (n_cells, n_slow) | Slow features |
| `adata.obsm` | `X_fast` | (n_cells, n_fast) | Fast features |
| `adata.obsm` | `X_u_pca` | (n_cells, 2) | PCA of direction cosines u (proj_kernel angular only) |
| `adata.obsm` | `vector_field` | (n_cells, n_pcs) | Vector field in PCA space (multi-dimensional) |
| `adata.obsm` | `X_vector_field` | (n_cells, 2) | Vector field in 2D embedding space |
| `adata.obs` | `potential` | (n_cells,) | Potential function U |
| `adata.obs` | `stationary` | (n_cells,) | Stationary distribution π |
| `adata.obs` | `vf_magnitude_2d` | (n_cells,) | 2D vector field magnitude |
| `adata.obsp` | `distances` | sparse | Diffusion operator P |
| `adata.uns['potentia']` | `stage1` | dict | Stage 1 results |
| `adata.uns['potentia']` | `stage2` | dict | Stage 2 results |
| `adata.uns['potentia']` | `params` | dict | Parameters used |

### `uns['potentia']['stage1']` Structure

```python
{
    'P': sparse.csr_matrix,       # Transition matrix
    'S': sparse.csr_matrix,       # Symmetric affinity matrix
    'indices': np.ndarray,         # Neighbor indices (n_cells, n_neighbors)
    'distances': np.ndarray,       # Neighbor distances
    'rho': np.ndarray,             # Local density
    'sigmas': np.ndarray,          # Adaptive bandwidth
    'n_neighbors': int
}
```

### `uns['potentia']['stage2']` Structure

```python
{
    'eigvals': np.ndarray,         # Eigenvalues
    'eigvecs_right': np.ndarray,   # Right eigenvectors
    'eigvecs_left': np.ndarray,    # Left eigenvectors
    'pi': np.ndarray,              # Stationary distribution
    'U': np.ndarray,               # Potential
    'b': np.ndarray,               # Vector field
    'time_scales': np.ndarray,     # Time scales
    'n_slow_features': int,
    'validation_metrics': dict
}
```

### `uns['potentia']['params']` Structure

```python
{
    'n_neighbors': int,
    'n_slow_features': int,
    'n_spectral_features': int,
    'diffusion_time': int,
    'n_landmarks': int,
    'embedding_method': str,
    'kernel_mode': str,
    'kernel_sigma': float,
    'radial_mode': str,
    'radial_scale': float
}
```

---

## Utility Functions

### H5AD Serialization

```python
from potentia.h5ad_serialization import (
    H5ADSerializer,
    ensure_h5ad_compatible,
    validate_h5ad_compatibility,
    serialize_analysis_results,
    make_h5ad_compatible
)
```

#### `H5ADSerializer`

```python
serializer = H5ADSerializer(max_depth=50)
serialized = serializer.serialize(data)
```

Convert data to H5AD-compatible format recursively.

#### `ensure_h5ad_compatible()`

```python
compatible_data = ensure_h5ad_compatible(data)
```

Convenience function for serialization.

#### `validate_h5ad_compatibility()`

```python
issues = validate_h5ad_compatibility(data, path="root")
```

Validate data and return list of issues found.

#### `serialize_analysis_results()`

```python
serialized = serialize_analysis_results(results_dict)
```

Serialize Potentia analysis results for H5AD storage.

---

## Mathematical Summary

### Three-Stage Algorithm

**Stage 1: Graph Construction**

1. k-nearest neighbors with adaptive local distance normalization
2. Fuzzy topological affinity matrix: `A_ij = exp(-(d_ij - ρ_i) / σ_i)`
3. Symmetrize: `S = (A + A^T) / 2`
4. Build diffusion operator: `P = D^{-1} S`

**Stage 2: Spectral Decomposition**

1. Compute eigendecomposition: `P φ_k = λ_k φ_k`, `ψ_k^T P = λ_k ψ_k^T`
2. Stationary distribution: `π = ψ_0`
3. Potential landscape: `U = -log(π)`
4. Time scales: `τ_k = -1 / log(λ_k)`
5. Vector field: `b ≈ -∇U` (using transition probabilities as weights)

**Stage 3: Embedding**

Spectral potential distance with predictive weighting:
```
w_k = λ_k^t / (1 - λ_k)
```

- Slow modes (λ_k ≈ 1): Cell identity
- Fast modes (λ_k ≪ 1): Cell state

### Vector Field Estimation (Updated)

The vector field is estimated using weighted least squares:

```
b_i = -∇U_i

where the gradient is computed as:
∇U_i = argmin_∇ Σ_j P_ij (U_j - U_i - ∇·(X_j - X_i))²
```

Key improvements:
- Uses transition probabilities P_ij as weights (not distance inverse)
- Minimum neighbor threshold: 2 (not PCA dimension)
- Regularization for numerical stability

### Projective Kernel Embedding

For the `proj_kernel` method:

1. **Weighted left eigenvector representation:**
   ```
   η_i = (√λ_1^t ψ_1(i), ..., √λ_M^t ψ_M(i))
   r_i = ||η_i||
   ρ_i = log(r_i + ε)
   u_i = η_i / r_i
   ```

2. **Kernel construction:**
   - Angular: `W_ij = exp(-(1 - |u_i·u_j|) / σ²)`
   - Projective: `W_ij = exp(-D_proj² / σ²)` where `D_proj² = r_i² + r_j² - 2r_i r_j |u_i·u_j|`

3. **Radial coordinate selection:**
   - `log`: ρ = log(r + ε)
   - `raw`: r
   - `log_squared`: ρ²

4. **Polar coordinate embedding:**
   ```
   x = radial × cos(θ)
   y = radial × sin(θ)
   ```

---

## Version History

- **0.1.0**: Initial release with three-stage algorithm, CLI, and plugins
