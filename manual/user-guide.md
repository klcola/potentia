# Potentia User Guide

This guide is for researchers using Potentia to analyze single-cell transcriptomics data, covering the complete workflow from installation to result interpretation.

---

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Data Preprocessing](#data-preprocessing)
4. [Running Potentia](#running-potentia)
5. [Understanding Results](#understanding-results)
6. [Choosing an Embedding Method](#choosing-an-embedding-method)
7. [Parameter Tuning Guide](#parameter-tuning-guide)
8. [Large-Scale Datasets](#large-scale-datasets)
9. [Plugin System](#plugin-system)
10. [Command Line Interface](#command-line-interface)
11. [Frequently Asked Questions](#frequently-asked-questions)

---

## Installation

```bash
# Basic install (CPU)
pip install -e .

# GPU acceleration (requires CUDA)
pip install -e ".[gpu]"

# With visualization tools
pip install -e ".[viz]"

# Install everything
pip install -e ".[all]"
```

Dependencies include: scanpy, numpy, scipy, scikit-learn, anndata. GPU acceleration requires faiss-gpu and torch.

---

## Quick Start

### Python API

```python
import scanpy as sc
import potentia

# Load and preprocess data
adata = sc.datasets.pbmc3k()
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# PCA on ALL genes — do not use HVG selection before PCA
sc.tl.pca(adata, n_comps=50, use_highly_variable=False, svd_solver='randomized')

# Run Potentia
potentia.potentia(adata, n_neighbors=30, n_slow_features=10, diffusion_time=10)

# View embedding
sc.pl.embedding(adata, basis='potentia', color='cell_type')
```

### Command Line

```bash
# Stage 1: graph construction (with preprocessing)
potentia stage1 data.h5ad --output stage1.h5ad --preprocess

# Stage 2: spectral decomposition
potentia stage2 stage1.h5ad --output stage2.h5ad

# Stage 3: embedding
potentia stage3-proj-kernel stage2.h5ad --output results.h5ad
```

---

## Data Preprocessing

Potentia requires the input AnnData object to already have PCA coordinates (`adata.obsm['X_pca']`). **Potentia requires PCA computed on all genes, not just highly variable genes (HVGs).** HVG selection discards genes that contribute to the slow identity modes that Potentia's spectral decomposition is designed to extract. Recommended preprocessing workflow:

```python
import scanpy as sc

adata = sc.read_h5ad('data.h5ad')

# 1. Quality control filtering
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)

# 2. Normalization
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# 3. PCA on ALL genes (do NOT select HVGs before this step)
sc.tl.pca(adata, n_comps=50, use_highly_variable=False, svd_solver='randomized')
```

**Important**: The standard scanpy workflow calls `sc.pp.highly_variable_genes()` before `sc.tl.pca()`, which causes `sc.tl.pca()` to default to `use_highly_variable=True` and compute PCA on HVGs only. For Potentia, you must explicitly set `use_highly_variable=False` to use all genes.

**Notes**:
- Batch correction (e.g. Harmony, BBKNN) is recommended before running Potentia
- Exclude mitochondrial and ribosomal genes to reduce noise
- PCA dimensions of 30–50 are recommended, covering 70%–90% cumulative variance

**Note on CLI `--preprocess`**: The CLI's `--preprocess` flag currently computes PCA using HVGs only (the scanpy default). For correct all-gene PCA, use the Python API as shown above, or compute PCA manually before using the CLI.

```bash
# CLI usage with pre-computed all-gene PCA (recommended)
# First compute PCA in Python with use_highly_variable=False,
# save the h5ad, then run CLI stages on it
potentia stage2 preprocessed.h5ad --output stage2.h5ad
potentia stage3-proj-kernel stage2.h5ad --output results.h5ad
```

---

## Running Potentia

### Basic Usage

```python
import potentia

potentia.potentia(
    adata,
    n_neighbors=30,                          # kNN neighbor count
    n_slow_features=10,                      # Number of slow features
    n_spectral_decomposition_features=21,    # Total spectral features
    diffusion_time=10,                       # Diffusion time
    embedding_method='proj_kernel',          # Embedding method
    kernel_mode='angular',                   # Kernel mode
    use_gpu=True                             # GPU acceleration
)
```

### Using the proj_kernel Method (Recommended)

```python
potentia.potentia(
    adata,
    embedding_method='proj_kernel',
    kernel_mode='angular',       # Based on direction cosines only
    kernel_sigma=0.5,            # Kernel bandwidth
    radial_mode='log',           # Log radial coordinate
    radial_scale=1.0,            # Radial scaling factor
    diffusion_time=10
)
```

### Using the proj_mds Method

```python
potentia.potentia(
    adata,
    embedding_method='proj_mds',
    diffusion_time=10,
    n_landmarks=5000
)
```

---

## Understanding Results

### Core Outputs

Potentia's core innovation is decomposing cell states into two orthogonal quantities:

| Quantity | Mathematical Definition | Biological Meaning | Storage Location |
|----------|------------------------|-------------------|------------------|
| **Direction cosine u** | η_i / ‖η_i‖ | Cell identity direction (type) | Intermediate computation |
| **Radial magnitude r** | ‖η_i‖ | State intensity (activity, maturity) | Intermediate computation |
| **2D embedding** | (ρ cos θ, ρ sin θ) | Visualization coordinates | `adata.obsm['X_potentia']` |

### Interpreting Direction Cosines u

- **u_i encodes the cell's "identity fingerprint"**: cells of the same type should have consistent u across conditions
- **u and -u are equivalent**: projective geometry naturally handles bidirectionality at differentiation bifurcation points
- **PCA of u** (`X_u_pca`): PCA reduction of high-dimensional u to 2D, useful for direct visualization of identity direction distributions

```python
# Access PCA of direction cosines (only available with proj_kernel angular mode)
u_pca = adata.obsm['X_u_pca']  # shape: (n_cells, 2)
```

### Interpreting Radial Magnitude r

- **High r**: Terminally differentiated cells, highly activated effector cells — prominent identity features
- **Low r**: Stem/progenitor cells, transitional states, quiescent states — ambiguous identity
- Along differentiation trajectories, r typically increases gradually

### Potential Function U and Vector Field

| Quantity | Location | Meaning |
|----------|----------|---------|
| `adata.obs['potential']` | One scalar per cell | Potential U = -log(π); low potential corresponds to stable regions |
| `adata.obsm['vector_field']` | One vector per cell | State change direction b ≈ -∇U |

### Complete Result Storage

| Location | Key | Description |
|----------|-----|-------------|
| `adata.obsm['X_potentia']` | 2D array | Embedding coordinates (ray plot) |
| `adata.obsm['X_phi']` | Matrix | Right eigenvectors |
| `adata.obsm['X_psi']` | Matrix | Left eigenvectors |
| `adata.obsm['X_slow']` | Matrix | Slow features (identity) |
| `adata.obsm['X_fast']` | Matrix | Fast features (state) |
| `adata.obsm['X_u_pca']` | 2D array | PCA of direction cosines u (proj_kernel angular only) |
| `adata.obs['potential']` | 1D array | Potential function U |
| `adata.obs['stationary']` | 1D array | Stationary distribution π |
| `adata.uns['potentia']` | dict | Complete Stage 1/2 results and parameters |

### Geometric Interpretation of the Ray Plot

- **Origin**: Cells with ambiguous identity (low r), such as stem/progenitor cells
- **Radial distance**: Further from the origin means more prominent identity features
- **Angular direction**: Cells at the same angle (same ray) have similar identity direction u
- **Bidirectional rays**: Rays extending in opposite directions from the origin represent two fate branches from the same progenitor

---

## Choosing an Embedding Method

| Method | Command/Parameter | Features | Use Case |
|--------|-------------------|----------|----------|
| `proj_kernel` | `stage3-proj-kernel` | Projective kernel + Laplacian eigenmaps | General recommendation; provides X_u_pca |
| `proj_mds` | `stage3-proj-mds` | Projective distance + Landmark MDS | When classic MDS embedding is needed |
| `original` | `stage3-spectral` | Spectral potential distance (right eigenvectors) | Compatibility with early implementation |

**Recommendation**: Use `proj_kernel` in most cases because it:
- Provides PCA of direction cosines u (`X_u_pca`), directly usable for identity analysis
- Preserves local neighborhood structure through Laplacian eigenmaps
- Supports both angular and projective kernel modes

---

## Parameter Tuning Guide

### Diffusion Time t (Most Critical Parameter)

Diffusion time t controls the persistence scale of identity definition:

| t Range | Effect | Use Case |
|---------|--------|----------|
| 1–5 | Preserves both local and global information | Exploring fine-grained heterogeneity, tracking state changes |
| 5–20 | Balances global and local | Default choice for medium datasets |
| 20–100 | Emphasizes globally stable identities | Defining cell types, cross-condition comparisons |
| 100–1000 | Retains only the slowest modes | Coarse-grained cell type identification |

**Selection strategy**:
1. Try multiple t values (e.g. 1, 10, 100) and observe result stability
2. Plot the eigenvalue decay curve λ_k^{2t} and choose the smallest t that saturates the slow variables
3. Examine `X_u_pca`: if u for the same cell type is too scattered, increase t

```python
# Compare different diffusion times
for t in [1, 10, 100]:
    potentia.potentia(adata, diffusion_time=t, embedding_method='proj_kernel')
    u_pca = adata.obsm['X_u_pca']
    # Analyze clustering stability of u_pca
```

### kNN Neighbor Count n_neighbors

| Value | Effect |
|-------|--------|
| 10–15 | Emphasizes local structure; graph may become disconnected |
| 20–30 | Balanced choice (default 30) |
| 30–50 | Enhances global connectivity; suitable for rare cells |

### Number of Slow Features n_slow_features

- Typically 10 (default)
- Can be determined by the eigenvalue gap method: find the largest λ_k / λ_{k+1} ratio
- Typical range: 10–30

### Kernel Parameters (proj_kernel Only)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `kernel_mode` | `angular` | `angular` uses direction cosines only, `projective` includes radial information |
| `kernel_sigma` | 0.5 | Kernel bandwidth. Increase to 1–2 if graph is disconnected; decrease to 0.3 if identities are blending |
| `radial_mode` | `log` | Radial coordinate: `log` (default, compresses dynamic range), `raw` (raw values), `log_squared` (amplifies differences) |
| `radial_scale` | 1.0 | Radial scaling. Reduce (e.g. to 0.2) if radial range is too large |

---

## Large-Scale Datasets

When the number of cells exceeds 50,000, use the landmark strategy:

```python
potentia.potentia(
    adata,
    n_landmarks=10000,   # Number of landmarks
    embedding_method='proj_kernel'
)
```

| Data Size | Recommended n_landmarks |
|-----------|------------------------|
| < 10,000 | No landmarks needed |
| 10,000–50,000 | 3,000–5,000 |
| 50,000–500,000 | 5,000–10,000 |
| > 500,000 | 10,000+ |

Memory estimation:

```python
from potentia.core import MemoryManager
info = MemoryManager.check_memory_requirements(n_cells=100000, n_features=50)
print(f"Estimated memory: {info['estimated_memory_gb']:.1f} GB")
print(f"Available memory: {info['available_memory_gb']:.1f} GB")
print(f"Feasible: {info['feasible']}")
```

---

## Plugin System

### Available Plugins

#### embedding — Scatter Plot Visualization

```bash
potentia plugin embedding results.h5ad --color cell_type --save plot.png
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--obsm-key` | X_potentia | Embedding coordinates key |
| `--color` | required | Color variable (obs column or gene name) |
| `--color-type` | categorical | categorical / continuous / auto |
| `--save` | required | Output file path |

#### vector_field — Vector Field Computation

```bash
potentia plugin vector_field results.h5ad --method project --output-key X_vf_proj
```

Two methods:
- **reestimate**: Re-estimate potential gradient in embedding space
- **project**: Project PCA-space vector field onto embedding space via local Jacobian

#### plot_dynamics — Dynamics Visualization

```bash
potentia plugin plot_dynamics results.h5ad --output dynamics.png \
    --elements scatter arrows stream --color cell_type
```

Supports combining multiple visualization elements: scatter (scatter plot), arrows (vector arrows), stream (streamlines), contours (contour lines), heatmap (heat map).

#### vector_field_evaluation — Vector Field Quality Evaluation

```bash
potentia plugin vector_field_evaluation results.h5ad --output-dir ./evaluation/
```

Evaluation metrics include: self-consistency, stability (across k values), local fit R², diffusion alignment, cross-validation.

---

## Command Line Interface

### Running Stages Individually

```bash
# Stage 1: graph construction
potentia stage1 data.h5ad --output stage1.h5ad --preprocess --n-neighbors 30

# Stage 2: spectral decomposition
potentia stage2 stage1.h5ad --output stage2.h5ad --n-slow-features 10

# Stage 3: embedding (three methods)
potentia stage3-spectral stage2.h5ad --output results.h5ad
potentia stage3-proj-mds stage2.h5ad --output results.h5ad
potentia stage3-proj-kernel stage2.h5ad --output results.h5ad --kernel-mode angular
```

### proj_kernel-Specific Parameters

```bash
potentia stage3-proj-kernel stage2.h5ad --output results.h5ad \
    --diffusion-time 10 \
    --n-landmarks 5000 \
    --kernel-mode angular \
    --kernel-sigma 0.5 \
    --radial-mode log \
    --radial-scale 1.0
```

### Common Options

| Option | Description |
|--------|-------------|
| `--force, -f` | Overwrite existing output file |
| `--no-gpu` | Disable GPU acceleration |

---

## Frequently Asked Questions

### All cells cluster at the origin in the ray plot

**Cause**: t is too large causing all r_i to approach 0, or n_slow_features is too small.
**Solution**: Reduce diffusion_time (e.g. from 50 to 5), or increase n_slow_features.

### The ray plot is disconnected or discontinuous

**Cause**: kernel_sigma is too small causing a disconnected graph, or n_neighbors is too small.
**Solution**: Increase kernel_sigma (e.g. from 0.5 to 1.0), or increase n_neighbors.

### The same cell type is split across multiple rays

**Cause**: diffusion_time is too small, retaining unstable fast variables.
**Solution**: Increase diffusion_time to filter out noise.

### u distributions are clearly separated across batches

**Cause**: Batch effects are not corrected.
**Solution**: Perform batch correction first (Harmony, BBKNN, etc.), then run Potentia.

### Out of memory

**Cause**: Dataset is too large without using landmarks.
**Solution**: Enable the n_landmarks parameter (set to 5000–10000), or downsample cells first.

### How to determine if t is appropriate?

1. Examine clustering compactness of the same cell type in `X_u_pca`: tighter u clustering means more appropriate t
2. Compare cosine similarity of u for the same cell type across different t values, and choose the smallest stable t
3. An overly fragmented ray plot indicates t is too small; all cells clustering at the origin indicates t is too large

### What is the difference between X_u_pca and X_potentia?

- **X_potentia**: Polar coordinate embedding (radial + angular), encoding both identity direction and state intensity
- **X_u_pca**: PCA of direction cosines u only, purely reflecting identity direction without state intensity influence
- When analyzing identity alone (excluding state intensity interference), `X_u_pca` is more appropriate

### How to compare cell identities across conditions?

```python
# Run Potentia on merged data
potentia.potentia(adata, embedding_method='proj_kernel', kernel_mode='angular')

# Compare in X_u_pca space
u_pca = adata.obsm['X_u_pca']
for ct in adata.obs['cell_type'].unique():
    mask = adata.obs['cell_type'] == ct
    # Compare u distribution of the same cell type across conditions
```
