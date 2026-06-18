# Potentia Best Practices Guide

A guide to using scanpy + Potentia for single-cell multi-omics data analysis, with emphasis on correct PCA input and result interpretation.

---

## Table of Contents

1. [Core Principle: Use All Genes for PCA](#core-principle-use-all-genes-for-pca)
2. [Standard Workflow](#standard-workflow)
3. [Multi-Omics Integration](#multi-omics-integration)
4. [Batch Correction Before Potentia](#batch-correction-before-potentia)
5. [Choosing Parameters by Data Type](#choosing-parameters-by-data-type)
6. [Interpreting Potentia Results](#interpreting-potentia-results)
7. [Gene-Level Analysis with Direction Cosines](#gene-level-analysis-with-direction-cosines)
8. [Common Pitfalls](#common-pitfalls)

---

## Core Principle: Use All Genes for PCA

**Potentia requires PCA computed on all genes, not just highly variable genes (HVGs).**

This is the single most important difference between Potentia and standard scanpy workflows. In a typical scanpy analysis, you select 2,000–5,000 HVGs before PCA to reduce noise and speed up computation. This works well for clustering and neighborhood-graph-based methods, which only need the dominant expression patterns.

Potentia, however, relies on the **full spectral structure** of the diffusion operator to decompose cell state into identity direction (u) and state intensity (r). The spectral decomposition is sensitive to the entire gene expression landscape:

- **HVG selection discards information**. Genes that are not "highly variable" across the full dataset may nonetheless contribute to the slow modes that define cell identity. Housekeeping genes, lowly expressed transcription factors, and genes with subtle but coherent variation across cell states can all carry identity information that HVG selection removes.

- **The diffusion operator captures global topology**. Potentia's graph construction and spectral decomposition extract the manifold's connectivity structure from the full expression space. Restricting to HVGs distorts this structure by projecting onto a subspace that emphasizes large-scale variance, potentially collapsing slow modes that encode subtle identity distinctions.

- **The slow modes need the full gene space**. The left eigenvectors ψ_k define the identity directions u. Each ψ_k is a function over all cells derived from the full expression matrix. When PCA is computed on HVGs only, the resulting diffusion operator reflects a truncated gene space, and the slow modes may fail to capture identity signals that depend on non-HVG contributions.

### Correct PCA computation

```python
import scanpy as sc

# ... preprocessing (QC, normalization, log1p) ...

# Compute PCA on ALL genes — do NOT select HVGs before this step
sc.tl.pca(adata, n_comps=50, use_highly_variable=False, svd_solver='randomized')
```

### Incorrect PCA computation (standard scanpy default)

```python
# WRONG for Potentia: this computes PCA on HVGs only
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.tl.pca(adata, n_comps=50)
# scanpy's pca() defaults to use_highly_variable=True when HVGs are flagged,
# so this silently restricts PCA to ~2000 genes
```

### Why this matters for multi-omics

In multi-omics datasets (RNA + ATAC, RNA + protein, multi-modal), the identity structure often depends on subtle coordinated patterns across many genes. HVG selection, which is optimized for capturing discrete cell types, may miss the continuous identity signals that Potentia's slow modes are designed to extract. Using all genes preserves the full spectral information needed for the identity-state decomposition.

---

## Standard Workflow

### Complete preprocessing pipeline

```python
import scanpy as sc
import potentia

# 1. Load data
adata = sc.read_h5ad('data.h5ad')

# 2. Quality control
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
# Optional: remove mitochondrial and ribosomal genes
adata = adata[:, ~adata.var_names.str.startswith('MT-')]
adata = adata[:, ~adata.var_names.str.startswith('RPS')]

# 3. Normalization
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# 4. PCA on ALL genes (critical step)
sc.tl.pca(adata, n_comps=50, use_highly_variable=False, svd_solver='randomized')

# 5. Optional: batch correction on PCA coordinates
# See section on batch correction below

# 6. Run Potentia
potentia.potentia(
    adata,
    n_neighbors=30,
    n_slow_features=10,
    diffusion_time=10,
    embedding_method='proj_kernel',
    kernel_mode='angular'
)

# 7. Visualize
sc.pl.embedding(adata, basis='potentia', color='cell_type')
```

### PCA component selection

| Gene count | Recommended n_comps | Rationale |
|-----------|---------------------|-----------|
| < 10,000 | 30 | Fewer genes, lower intrinsic dimensionality |
| 10,000–25,000 | 50 | Standard; captures most variance |
| > 25,000 | 50–100 | More genes may need more components; check cumulative variance |

Check cumulative variance explained:

```python
import numpy as np
var_ratio = adata.uns['pca']['variance_ratio']
cumulative = np.cumsum(var_ratio)
print(f"Cumulative variance at 50 PCs: {cumulative[49]:.3f}")
# Aim for 70-90% cumulative variance
```

---

## Multi-Omics Integration

### RNA + ATAC (chromatin accessibility)

For paired RNA-ATAC datasets, you have two options:

**Option A: RNA-only PCA (recommended for identity analysis)**

Potentia's identity decomposition is based on gene expression. Use all-gene PCA from the RNA modality:

```python
# Use RNA modality for PCA
sc.tl.pca(adata, n_comps=50, use_highly_variable=False, svd_solver='randomized')

# Run Potentia on RNA-based PCA
potentia.potentia(adata, embedding_method='proj_kernel', kernel_mode='angular')

# ATAC data can be overlaid on the Potentia embedding post hoc
# For example: correlate peak accessibility with identity direction u
```

**Option B: Joint embedding via weighted PCA**

If you want to incorporate ATAC information into the PCA:

```python
# Create a joint feature matrix
# Example: use gene activity scores from ATAC + RNA expression
import scipy.sparse as sp

# Assume X_rna and X_atac_gene_activity are both log-normalized
X_joint = sp.hstack([adata.layers['X_rna'], adata.obsm['X_gene_activity']])

# Compute PCA on the joint matrix
from sklearn.decomposition import PCA
pca = PCA(n_components=50, svd_solver='randomized')
adata.obsm['X_pca'] = pca.fit_transform(X_joint.toarray() if sp.issparse(X_joint) else X_joint)

potentia.potentia(adata, embedding_method='proj_kernel', kernel_mode='angular')
```

### RNA + Protein (CITE-seq)

For CITE-seq data with surface protein measurements:

```python
# Use all-gene RNA PCA for Potentia
sc.tl.pca(adata, n_comps=50, use_highly_variable=False, svd_solver='randomized')

# Run Potentia
potentia.potentia(adata, embedding_method='proj_kernel', kernel_mode='angular')

# Compare protein expression with identity direction u
u_pca = adata.obsm['X_u_pca']
protein_data = adata.obsm['protein_counts']  # or wherever protein data is stored
```

### Multi-batch or multi-condition integration

When combining data from multiple experiments or conditions:

```python
# Concatenate all batches
import anndata as ad
adata_combined = ad.concat([adata_batch1, adata_batch2], merge='same')

# Normalize jointly
sc.pp.normalize_total(adata_combined, target_sum=1e4)
sc.pp.log1p(adata_combined)

# PCA on all genes from the combined dataset
sc.tl.pca(adata_combined, n_comps=50, use_highly_variable=False, svd_solver='randomized')

# Apply batch correction (see next section)
# Then run Potentia on the corrected PCA
potentia.potentia(adata_combined, embedding_method='proj_kernel', kernel_mode='angular')
```

---

## Batch Correction Before Potentia

Batch correction should be applied **to the PCA coordinates** before running Potentia, not to the raw expression matrix. Potentia's graph construction operates on the PCA space, so correcting at the PCA level ensures the diffusion operator reflects biological rather than technical variation.

### Harmony (recommended)

```python
import harmonypy

# Compute all-gene PCA first
sc.tl.pca(adata, n_comps=50, use_highly_variable=False, svd_solver='randomized')

# Run Harmony on PCA coordinates
data_mat = adata.obsm['X_pca'].copy()
meta_data = adata.obs[['batch']].copy()  # or multiple covariates: ['batch', 'donor']

ho = harmonypy.run_harmony(data_mat, meta_data, 'batch', max_iter_harmony=20)

# Replace PCA with Harmony-corrected coordinates
adata.obsm['X_pca'] = ho.Z_corr

# Run Potentia on corrected PCA
potentia.potentia(adata, embedding_method='proj_kernel', kernel_mode='angular')
```

### BBKNN

```python
# Compute all-gene PCA
sc.tl.pca(adata, n_comps=50, use_highly_variable=False, svd_solver='randomized')

# BBKNN modifies the neighbor graph, not PCA directly
# After BBKNN, you need to re-extract PCA for Potentia
# BBKNN is less straightforward to integrate with Potentia;
# prefer Harmony for batch correction before Potentia
```

### Important note on batch correction

Over-correction can remove genuine biological variation that Potentia's slow modes are designed to capture. If you expect batch effects to be confounded with cell types, run Potentia with and without batch correction and compare the identity directions (`X_u_pca`).

---

## Choosing Parameters by Data Type

### Default parameters (starting point)

| Parameter | Default | When to change |
|-----------|---------|----------------|
| `n_neighbors` | 30 | Increase (40–50) for rare cell types; decrease (15–20) for small datasets |
| `n_slow_features` | 10 | Increase (15–20) for complex differentiation hierarchies |
| `diffusion_time` | 10 | See tuning guide below |
| `n_landmarks` | 5000 | Increase for >50k cells |
| `kernel_mode` | `angular` | Use `projective` when radial differences between cell states are important |
| `kernel_sigma` | 0.5 | Increase if ray plot is disconnected; decrease if identities are blending |

### Diffusion time by analysis goal

| Goal | Recommended t | Rationale |
|------|---------------|-----------|
| Discover rare subtypes | 1–5 | Retains fast modes that distinguish subtle states |
| Standard cell type identification | 5–20 | Balances identity stability and detail |
| Cross-condition comparison | 20–100 | Emphasizes globally stable identities |
| Coarse-grained classification | 100–1000 | Retains only the slowest identity modes |

### Dataset-size recommendations

| Cell count | n_neighbors | n_landmarks | Notes |
|-----------|-------------|-------------|-------|
| < 5,000 | 15–20 | Not needed | Small datasets; local structure is key |
| 5,000–50,000 | 30 | Not needed | Standard; default parameters work well |
| 50,000–500,000 | 30–40 | 5,000–10,000 | Use landmarks; increase n_neighbors for connectivity |
| > 500,000 | 40–50 | 10,000+ | Use landmarks; consider downsampling for initial exploration |

---

## Interpreting Potentia Results

### The identity-state decomposition

Potentia decomposes each cell's position in spectral space into two orthogonal components:

- **Identity direction u** (`X_u_pca`): The direction on the unit sphere, encoding "what" the cell is (cell type). Cells with similar u have similar identities, regardless of activation state.
- **State intensity r**: The radial magnitude, encoding "how much" the cell expresses its identity. Related to activation level, maturity, or differentiation progress.

This decomposition enables analyses that are not possible with standard dimensionality reduction:

| Question | What to examine |
|----------|----------------|
| Are these the same cell type across conditions? | Compare u distributions in `X_u_pca` |
| Are cells in different activation states? | Compare r distributions within the same u cluster |
| Is there a continuous differentiation trajectory? | Examine u and r along the trajectory — u should change at fate bifurcations, r may change monotonically |
| Which genes drive a specific identity transition? | Compute gene driving efficacy using u and ψ (see next section) |

### The ray plot geometry

The default Potentia embedding (`X_potentia`) is a polar-coordinate ray plot:

- **Origin**: Cells with low r (ambiguous identity, stem/progenitor states)
- **Radial distance**: How prominently a cell expresses its identity
- **Angular direction**: Cells at the same angle share identity direction u
- **Opposite rays**: Two rays extending in opposite directions from the origin represent two fate branches from a common progenitor (a consequence of projective geometry: u and -u are equivalent)

### Comparing X_u_pca and X_potentia

| Feature | `X_potentia` | `X_u_pca` |
|---------|-------------|------------|
| Encodes | Both identity and state | Identity only |
| Coordinates | Polar (radial + angular) | Cartesian (PCA of u) |
| Sensitive to r | Yes | No |
| Best for | Overall visualization, identifying fate branches | Pure identity comparison, clustering |
| Availability | All methods | `proj_kernel` with `kernel_mode='angular'` only |

Use `X_u_pca` when you want to compare cell identities without the confounding effect of state intensity (e.g., comparing the same cell type across activation conditions).

---

## Gene-Level Analysis with Direction Cosines

Potentia's spectral structure enables quantifying how individual genes contribute to identity transitions. This is a core advantage over correlation-based methods.

### Computing gene loadings on slow modes

Each gene's expression vector can be projected onto the slow modes (left eigenvectors ψ_k):

```python
import numpy as np

# Get left eigenvectors and eigenvalues
psi = adata.obsm['X_psi']     # left eigenvectors (n_cells, n_spectral)
eigvals = adata.uns['potentia']['stage2']['eigvals']

# Get gene expression matrix (log-normalized, centered)
X = adata.X
if hasattr(X, 'toarray'):
    X = X.toarray()
gene_means = X.mean(axis=0)
X_centered = X - gene_means  # center per gene

# Compute loadings: L_gk = sum_i f_g(i) * psi_k(i)
# Only use the slow modes (columns 1 to n_slow+1, excluding the trivial k=0)
n_slow = 10
psi_slow = psi[:, 1:n_slow+1]  # exclude trivial eigenvector

# Gene loadings matrix: (n_genes, n_slow)
gene_loadings = X_centered.T @ psi_slow  # each row is a gene, each column a slow mode
```

### Defining identity transition direction

```python
# Define source and target populations
source_mask = adata.obs['cell_type'] == 'Fibroblast'
target_mask = adata.obs['cell_type'] == 'iPS'

# Get identity directions for these populations
u = adata.obsm['X_pca']  # or compute from psi if available
u_source = u[source_mask].mean(axis=0)
u_target = u[target_mask].mean(axis=0)

# Projective alignment (handle u ≈ -u equivalence)
if np.dot(u_source, u_target) < 0:
    u_source = -u_source

# Transition direction
delta_u = u_target - u_source
delta_u = delta_u / np.linalg.norm(delta_u)
```

### Computing gene driving efficacy

```python
# Diffusion time
t = 10

# Weight loadings by eigenvalue powers
weighted_loadings = gene_loadings * eigvals[1:n_slow+1]**t  # (n_genes, n_slow)

# Gene driving efficacy = weighted_loadings . delta_u
efficacy = weighted_loadings @ delta_u  # (n_genes,)

# Rank genes by efficacy
gene_ranking = pd.DataFrame({
    'gene': adata.var_names,
    'efficacy': efficacy
}).sort_values('efficacy', ascending=False)

print("Top identity-driving genes:")
print(gene_ranking.head(20))
print("\nTop identity-opposing genes:")
print(gene_ranking.tail(20))
```

### Multi-scale gene classification

By varying diffusion time t, you can classify genes by their timescale of action:

```python
t_values = [1, 5, 10, 50, 100, 500, 1000]
efficacy_curves = {}

for t in t_values:
    weighted = gene_loadings * eigvals[1:n_slow+1]**t
    efficacy_curves[t] = weighted @ delta_u

# Classify genes by efficacy curve shape
# - Identity-defining factors: high efficacy at large t (slow decay)
# - Fate-branch regulators: peak efficacy at intermediate t
# - Transient response genes: efficacy vanishes at large t
# - Non-directional: efficacy ≈ 0 at all t
```

---

## Common Pitfalls

### 1. Using HVG-filtered PCA

**Symptom**: Identity directions (u) are noisy; same cell types appear fragmented in `X_u_pca`; ray plot lacks coherent structure.

**Cause**: PCA computed on HVGs discards genes that contribute to slow identity modes.

**Fix**: Recompute PCA with `use_highly_variable=False`:
```python
sc.tl.pca(adata, n_comps=50, use_highly_variable=False, svd_solver='randomized')
```

### 2. Batch effects confounded with identity

**Symptom**: Same cell type from different batches forms separate clusters in `X_u_pca`.

**Cause**: Batch effects dominate slow modes when they are larger than biological variation.

**Fix**: Apply Harmony or similar batch correction to PCA coordinates before running Potentia. Verify that batch correction does not over-correct by checking that known distinct cell types remain separated.

### 3. Too few PCA components

**Symptom**: Ray plot appears compressed; identity directions lack resolution.

**Cause**: Insufficient PCA components to capture the full spectral structure.

**Fix**: Increase `n_comps` in PCA (e.g., from 30 to 50 or 100). Check cumulative variance explained.

### 4. Diffusion time too large

**Symptom**: All cells cluster at the origin in the ray plot; r values approach zero.

**Cause**: Large t causes λ_k^t to vanish for all but the slowest mode, collapsing r.

**Fix**: Reduce diffusion_time (e.g., from 100 to 10). Examine the eigenvalue decay to choose an appropriate t.

### 5. Diffusion time too small

**Symptom**: Ray plot is fragmented with many disconnected rays; same cell type appears on multiple rays.

**Cause**: Small t retains fast modes (noise) alongside slow modes (identity), fragmenting identity directions.

**Fix**: Increase diffusion_time to filter fast modes. Check `X_u_pca` for clustering consistency.

### 6. Graph disconnected

**Symptom**: ValueError or poor embedding with isolated clusters.

**Cause**: `n_neighbors` too small or `kernel_sigma` too small, resulting in a disconnected kNN graph.

**Fix**: Increase `n_neighbors` (e.g., from 15 to 30) or increase `kernel_sigma` (e.g., from 0.5 to 1.0).

### 7. Using CLI Stage 3 after Python API Stage 2

**Symptom**: Stage 3 CLI produces incorrect results or uses default eigenvalues.

**Cause**: Known bug — Stage 3 CLI reads from the legacy format `adata.uns['potentia_stage2']` only, not the new format `adata.uns['potentia']['stage2']` used by the Python API.

**Fix**: Use the same entry point for the entire pipeline (both CLI or both Python API). If you must mix, manually copy results:
```python
# Workaround: copy new format to legacy format
adata.uns['potentia_stage2'] = adata.uns['potentia']['stage2']
adata.write_h5ad('stage2.h5ad')
```

### 8. Comparing identities across datasets

**Symptom**: Identity directions are not comparable between separately processed datasets.

**Cause**: Spectral decomposition is computed independently per dataset, so eigenvectors are not aligned.

**Fix**: Always concatenate datasets before running Potentia. Run PCA and Potentia on the combined data, then subset results for per-dataset analysis:
```python
# Correct: concatenate first
adata_combined = ad.concat([adata1, adata2], merge='same')
# ... preprocess, PCA, batch correction ...
potentia.potentia(adata_combined, embedding_method='proj_kernel', kernel_mode='angular')

# Then split for analysis
mask1 = adata_combined.obs['batch'] == 'batch1'
u_pca_1 = adata_combined[mask1].obsm['X_u_pca']
u_pca_2 = adata_combined[~mask1].obsm['X_u_pca']
```

### 9. Memory issues with large datasets

**Symptom**: Out-of-memory error during Potentia.

**Cause**: Large cell count with dense matrix operations.

**Fix**: Use the landmark strategy:
```python
from potentia.core import MemoryManager
info = MemoryManager.check_memory_requirements(n_cells=adata.n_obs, n_features=50)
if not info['feasible']:
    potentia.potentia(adata, n_landmarks=5000, embedding_method='proj_kernel')
```
