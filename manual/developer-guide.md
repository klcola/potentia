# Potentia Developer Guide

This document is for developers who want to understand the Potentia code architecture, extend it, or contribute code.

---

## Table of Contents

1. [Development Environment Setup](#development-environment-setup)
2. [Code Architecture Overview](#code-architecture-overview)
3. [Three-Stage Data Flow](#three-stage-data-flow)
4. [Entry Points and Call Paths](#entry-points-and-call-paths)
5. [AnnData Storage Conventions](#anndata-storage-conventions)
6. [Extension Development](#extension-development)
7. [Numerical Stability Patterns](#numerical-stability-patterns)
8. [Testing](#testing)
9. [Code Style and Conventions](#code-style-and-conventions)
10. [Known Design Issues](#known-design-issues)

---

## Development Environment Setup

```bash
# Basic install (CPU)
pip install -e .

# Install with dev dependencies (pytest, black, flake8, mypy)
pip install -e ".[dev]"

# Install with GPU support (faiss-gpu, torch)
pip install -e ".[gpu]"

# Install everything
pip install -e ".[all]"
```

Running tests:

```bash
pytest                              # Run all tests
pytest tests/unit/test_stage1.py -v # Run a single test file
pytest -k "test_build" -v           # Run tests matching a name
pytest --cov=potentia --cov-report=html  # Generate coverage report
pytest -m "not slow"                # Skip slow tests
```

Test markers (defined in `pytest.ini`):
- `slow` — expensive tests, deselect with `-m "not slow"`
- `biological` — tests requiring biological data

---

## Code Architecture Overview

```
potentia/
├── core/                          # Core algorithms
│   ├── stage1_graph.py            # GraphBuilder — adaptive graph construction
│   ├── stage2_spectral.py         # SpectralDynamicsExtractor — spectral decomposition
│   ├── stage3/                    # Embedding methods
│   │   ├── base.py                # Stage3Embedding abstract base class
│   │   ├── original.py            # OriginalEmbedding (right eigenvectors)
│   │   ├── proj_mds.py            # ProjectiveMDS (left eigenvectors)
│   │   └── proj_kernel.py         # ProjectiveKernel (left eigenvectors)
│   ├── hybrid_compute.py          # HybridPotentia orchestrator + MemoryManager
│   └── scanpy_integration.py      # ScanpyDataPreprocessor (unused in main pipeline)
├── integration/
│   └── scanpy_api.py              # potentia() main API + scanpy namespace patch
├── plugins/
│   ├── __init__.py                # Plugin discovery, loading, validation
│   ├── embedding/                 # Scatter plot visualization
│   ├── vector_field/              # Vector field re-estimation/projection
│   ├── plot_dynamics/             # Dynamics plotting (with core.py submodule)
│   └── vector_field_evaluation/   # Vector field quality evaluation
├── h5ad_serialization.py          # H5AD serialization utilities (currently unused by pipeline)
├── vector_field_evaluation.py     # Standalone vector field evaluation script
└── __main__.py                    # CLI entry point (argparse subcommands)
```

Dependency graph:

```
potentia/__init__.py
  → integration/scanpy_api.py (potentia function)
    → core/hybrid_compute.py (HybridPotentia)
      → core/stage1_graph.py (GraphBuilder)
      → core/stage2_spectral.py (SpectralDynamicsExtractor)
      → core/stage3/ (get_embedding_method factory)
        → base.py → original.py / proj_mds.py / proj_kernel.py

potentia/__main__.py (CLI)
  → directly references core/ stage classes and plugins/

plugins/vector_field/plugin.py
  → reads neighbors and transition probabilities from adata.uns['potentia']['stage1']
  → reads adata.obs['potential'] / adata.obsm['vector_field']
  → reads adata.obsm['X_potentia']
```

---

## Three-Stage Data Flow

### Stage 1 → Stage 2

```
Stage 1 output:
  P (sparse csr_matrix, n_cells × n_cells)  — diffusion operator (row-stochastic matrix)
  distances (n_cells × n_neighbors)         — kNN distances
  indices (n_cells × n_neighbors)            — kNN neighbor indices

Stage 2 consumes:
  P (diffusion operator)
  X_pca (optional, for vector field estimation)
```

### Stage 2 → Stage 3

```
Stage 2 output (spectral_results dict):
  eigvals (n_spectral,)             — eigenvalues (descending)
  eigvecs_right (n_cells, n_spectral) — right eigenvectors φ
  eigvecs_left (n_cells, n_spectral)  — left eigenvectors ψ
  pi (n_cells,)                     — stationary distribution
  U (n_cells,)                      — potential function U = -log(π)
  b (n_cells, n_dims)               — vector field
  time_scales (n_spectral,)         — characteristic time scales
  n_slow_features (int)
  validation_metrics (dict)

Stage 3 consumes:
  OriginalEmbedding:  eigvecs_right[:, 1:n_slow+1], eigvals[1:n_slow+1]
  ProjectiveMDS:      eigvecs_left[:, 1:n_slow+1],  eigvals[1:n_slow+1]
  ProjectiveKernel:   eigvecs_left[:, 1:n_slow+1],  eigvals[1:n_slow+1]
```

**Critical distinction**: `OriginalEmbedding` uses **right** eigenvectors (φ), `ProjectiveMDS` and `ProjectiveKernel` use **left** eigenvectors (ψ).

### ProjectiveKernel Internal Flow

```
_compute_eta_representation():
  η_i = ψ[:, 1:M+1] × √(λ[1:M+1]^t)
  r_i = ‖η_i‖
  ρ_i = log(r_i + ε)
  u_i = η_i / r_i            — direction cosines (identity direction on unit sphere)
  u_pca_ = PCA(u)             — PCA of u (angular mode only)

_build_projective_kernel():
  angular:    W_ij = exp(-(1 - |u_i·u_j|) / σ²)
  projective: W_ij = exp(-D_proj² / σ²), D_proj² = r_i² + r_j² - 2r_i r_j|u_i·u_j|

_spectral_embedding_from_kernel():
  L_sym = I - D_W^{-1/2} W D_W^{-1/2}
  Take eigenvectors of smallest non-zero eigenvalues of Laplacian → angular coordinates z
  (For large datasets: landmark approximation + direction-cosine-weighted interpolation)

_polar_coordinates():
  θ = atan2(z[:,1], z[:,0])
  Radial coordinate based on radial_mode: log(r+ε) / r / ρ²
  (x, y) = (radial × cos θ, radial × sin θ)
```

---

## Entry Points and Call Paths

There are three ways to run Potentia:

### 1. Python API (`integration/scanpy_api.py`)

```python
import potentia
potentia.potentia(adata, ...)
# or via scanpy namespace
import scanpy as sc
sc.tl.potentia(adata, ...)
```

- Requires `adata.obsm['X_pca']` to exist
- Auto-patches into `sc.tl` and `sc.pl` on import — the patching code is a module-level call in `scanpy_api.py` that fires when `__init__.py` imports it
- Stores results via `_store_potentia_results()`

### 2. CLI (`__main__.py`)

```bash
potentia stage1 input.h5ad --output stage1.h5ad
potentia stage2 stage1.h5ad --output stage2.h5ad
potentia stage3-proj-kernel stage2.h5ad --output results.h5ad
```

- Each stage reads/writes an h5ad file
- Uses **dual format storage**: `adata.uns['potentia']['stageN']` (new format) and `adata.uns['potentia_stageN']` (legacy format) for backward compatibility
- **Bug**: Stage 3 CLI reads spectral_results from legacy format only (`potentia_stage2`), not the new format — interop with scanpy API output will fail. Additionally, it only reads `eigenvalues` and `n_slow_features` from UNS (not `pi`, `U`, `b`, `time_scales`), so Stage 3 via CLI gets a partial `spectral_results` dict
- Has inline 2D vector field computation after Stage 3 (not in any reusable module)

### 3. Direct Instantiation

```python
from potentia.core import HybridPotentia
runner = HybridPotentia(embedding_method='proj_kernel', kernel_mode='angular')
results = runner.run(X_pca, n_neighbors=30)
```

---

## AnnData Storage Conventions

### Standard Storage Locations

| Location | Key | Description |
|----------|-----|-------------|
| `adata.obsm` | `X_potentia` | 2D embedding coordinates |
| `adata.obsm` | `X_phi` | Right eigenvectors |
| `adata.obsm` | `X_psi` | Left eigenvectors |
| `adata.obsm` | `X_slow` | Slow features (cell identity) |
| `adata.obsm` | `X_fast` | Fast features (cell state) |
| `adata.obsm` | `X_u_pca` | PCA of direction cosines u (proj_kernel angular only) |
| `adata.obsm` | `vector_field` | PCA-space vector field |
| `adata.obsm` | `X_vector_field` | 2D embedding-space vector field (CLI only) |
| `adata.obs` | `potential` | Potential function U (scalar, in obs not obsm) |
| `adata.obs` | `stationary` | Stationary distribution π |
| `adata.obsp` | `distances` | Diffusion operator P (misleading key name — it's a transition matrix, not distances) |
| `adata.uns['potentia']` | `stage1` | Stage 1 results |
| `adata.uns['potentia']` | `stage2` | Stage 2 results |
| `adata.uns['potentia']` | `params` | Run parameters |

### Storage Differences

The Python API and CLI have slight differences in storage locations:
- The Python API stores the vector field as `adata.obsm['vector_field']` (multi-dimensional PCA space)
- The CLI stores the 2D embedding-space vector field as `adata.obsm['X_vector_field']`
- Convention: bare keys for multi-dimensional data (e.g. `vector_field`), `X_` prefix for 2D reduced data (e.g. `X_vector_field`)
- The `vector_field` plugin's `_get_potential()` and `_get_vector_field()` functions check multiple possible locations in priority order to handle legacy data

---

## Extension Development

### Adding a New Embedding Method

1. Create a new module under `potentia/core/stage3/`, inheriting from `Stage3Embedding`:

```python
# potentia/core/stage3/my_embedding.py
from .base import Stage3Embedding

class MyEmbedding(Stage3Embedding):
    def __init__(self, embedding_dim=2, diffusion_time=10,
                 n_landmarks=5000, random_state=42, **kwargs):
        super().__init__(embedding_dim, diffusion_time, n_landmarks, random_state)
        # Custom parameters

    def compute_embedding(self, spectral_results):
        # Implement embedding logic
        # Available: spectral_results['eigvecs_left'], spectral_results['eigvals'], etc.
        return embedding  # shape: (n_cells, embedding_dim)
```

2. Register in `potentia/core/stage3/__init__.py`:
   - Import the new class
   - Add a mapping in the `get_embedding_method()` factory function

3. Update the `embedding_method` parameter documentation in `potentia/integration/scanpy_api.py`'s `potentia()` function.

4. Add a corresponding CLI subcommand in `potentia/__main__.py` (if needed).

5. Add tests in `tests/unit/test_stage3.py`.

### Adding a New Plugin

1. Create a subdirectory under `potentia/plugins/` with `__init__.py` and `plugin.py`:

```
potentia/plugins/my_plugin/
├── __init__.py
└── plugin.py
```

2. The plugin must expose two functions:

```python
# potentia/plugins/my_plugin/plugin.py

def setup_parser(parser):
    """Add argparse arguments."""
    parser.add_argument('input', help='Input h5ad file')
    parser.add_argument('--option', default='value', help='Option description')

def run(adata, args):
    """Execute plugin logic."""
    # Read potentia results from adata
    embedding = adata.obsm['X_potentia']
    # ...
```

3. The plugin system will auto-discover it: `plugins/__init__.py` scans subdirectories with `__init__.py` and loads via `importlib`. Note: plugin validation (`setup_parser`/`run` callable check) is NOT automatic during discovery — it only runs when the CLI invokes a plugin via `_handle_plugin_command()`. Each plugin's `__init__.py` re-exports `setup_parser` and `run` from its `plugin.py` submodule.

4. CLI usage:

```bash
potentia plugin my_plugin input.h5ad --option value
```

### Passing New Results Through HybridPotentia

If a new embedding method produces extra results that need to be stored in AnnData:

1. Save results as instance attributes in `compute_embedding()` (e.g. `self.my_result_`)
2. Add corresponding keys in the result dict in `HybridPotentia.run()`
3. Write to `adata.obsm` / `adata.obs` / `adata.uns` in `_store_potentia_results()`
4. Handle similarly in the CLI's `_run_stage3()`

---

## Numerical Stability Patterns

The codebase uses several patterns for numerical robustness:

| Pattern | Example | Purpose |
|---------|---------|---------|
| FAISS → sklearn fallback | `stage1_graph.py` | Graceful degradation when GPU unavailable |
| GPU FAISS → CPU FAISS fallback | `stage1_graph.py` | Fallback within FAISS when GPU init fails |
| Sparse → dense eigensolver fallback | `proj_kernel.py` | Use `np.linalg.eigh` when `eigsh` fails |
| `eigh` instead of `eig` for symmetric matrices | `original.py`, `proj_mds.py`, `proj_kernel.py` | Both correctness and stability |
| `solve` → zeros on failure | `stage2_spectral.py` | Return zeros when `np.linalg.solve` fails on singular matrix |
| `solve` → `lstsq` fallback | `vector_field/plugin.py` | Robust solve for singular matrices |
| `solve` → skip cell | `__main__.py` inline VF | `try: solve except: continue` — skips cell rather than zeroing |
| Clamping | `np.clip()`, `np.maximum(x, 1e-12)` | Prevent division by zero or overflow |
| `np.nan_to_num()` | Multiple locations | Handle NaN values |
| Exponent clamping | `np.clip(-d_norm, -700, 700)` before `np.exp()` | Prevent overflow in affinity computation (`stage1_graph.py`) |
| Regularization | `reg * np.eye()` | Numerical stability in weighted least squares |
| Eigenvalue truncation | `np.minimum(time_scales, 1e8)`, `np.maximum(eigvals[:d], 0)` | Cap extreme values |
| Force symmetrization | `(B + B.T) / 2` before eigendecomposition | Ensure matrix symmetry for `eigh` (`original.py`) |
| `warnings.warn()` | Core modules | Non-fatal issue notification |

**Note**: Core modules do not use the Python `logging` module; all output goes through `print()` and `warnings.warn()`. The sole exception is the `plot_dynamics` plugin which uses `logging.getLogger(__name__)`.

---

## Testing

### Test Data Generators

Located in `tests/data/generators.py`:

| Generator | Returns | Purpose |
|-----------|---------|---------|
| `make_sphere` | X (n_cells, n_dim) | Uniform points on a sphere |
| `make_double_well` | X, U, grad | Double-well potential |
| `make_chain_graph` | P (sparse) | Linear chain diffusion operator |
| `make_ring_graph` | P (sparse) | Ring diffusion operator |
| `make_two_well_data` | X (n_cells, 2) | Two Gaussian clusters |
| `make_varied_density_data` | X, labels | Non-uniform density data |
| `make_swiss_roll` | X, t | Swiss roll manifold |
| `make_diffusion_operator_from_data` | P (sparse) | Simplified diffusion operator |

Stage 3 tests define their own `make_spectral_results()` that generates synthetic eigenvectors/eigenvalues via QR decomposition, bypassing Stages 1–2.

### Test File Structure

```
tests/
├── __init__.py
├── data/
│   ├── __init__.py
│   └── generators.py         # Synthetic data generators
└── unit/
    ├── __init__.py
    ├── test_stage1.py                  # Graph construction tests
    ├── test_stage2.py                  # Spectral decomposition tests
    ├── test_stage3.py                  # Embedding tests
    └── test_storage_conventions.py     # AnnData storage key convention tests
```

---

## Code Style and Conventions

- **Formatter**: `black` (no config file, uses defaults)
- **Linter**: `flake8` (no config file)
- **Type checker**: `mypy` (no config file)
- **Running**:

```bash
black potentia/ tests/
flake8 potentia/ tests/
mypy potentia/
```

- No `pyproject.toml`, `Makefile`, `tox.ini`, or `.pre-commit-config.yaml`

---

## Known Design Issues

1. **ScanpyDataPreprocessor unused**: `ScanpyDataPreprocessor` in `core/scanpy_integration.py` is a standalone preprocessing utility, but neither the CLI nor the scanpy API calls it. The CLI implements preprocessing inline in `_run_stage1()`, and the scanpy API requires users to preprocess themselves.

2. **CLI dual format storage**: For backward compatibility, the CLI stores results in both `adata.uns['potentia']['stageN']` and `adata.uns['potentia_stageN']`. New code should use the new format.

3. **CLI Stage 3 bug**: Stage 3 CLI reads spectral_results from the legacy format only (`potentia_stage2`), not the new format (`potentia.stage2`). This means running Stage 2 via the Python API and then Stage 3 via CLI will fail to find eigenvalues. Additionally, the reconstructed `spectral_results` dict is partial — it only has `eigvecs_right`, `eigvecs_left`, `eigvals`, and `n_slow_features`, missing `pi`, `U`, `b`, `time_scales`, and `validation_metrics`.

4. **Inline 2D vector field computation**: The CLI's `_run_stage3()` contains ~48 lines of 2D vector field code (defined as local functions inside the function), not extracted into a reusable module.

5. **No logging module**: Core algorithms use `print()` for output, which prevents log level control. The `plot_dynamics` plugin is the only module using `logging`.

6. **`psutil` undeclared dependency**: `hybrid_compute.py` imports `psutil` for memory estimation but it is not declared in `requirements.txt`.

7. **Unused dependencies in requirements.txt**: `networkx`, `umap-learn`, and `tqdm` are listed in `requirements.txt` but never imported anywhere in the codebase.

8. **`seaborn` should be optional**: `seaborn` is listed as a core dependency in `requirements.txt` but is only used by plugins, not core. It should arguably be in the `[viz]` extras only.

9. **`faiss-cpu` as required dependency**: `faiss-cpu` is a required dependency but the code handles its absence gracefully (falls back to sklearn). Installing on platforms without a compatible FAISS build will fail even though the code would work without it.

10. **`vector_field_evaluation.py` duplicates plugin**: The standalone module `potentia/vector_field_evaluation.py` (590 lines) duplicates the `vector_field_evaluation` plugin functionality with slightly different defaults.

11. **`plot_dynamics` plugin defaults mismatch**: The plugin defaults to `--obsm-key X_potentia_original` and `--vectorfield-key X_potentia_vector_field`, which don't match the pipeline's actual storage keys (`X_potentia`, `X_vector_field` / `vector_field`).

12. **`embedding` plugin hardcodes Chinese font**: `embedding/plugin.py` line 19 inserts `WenQuanYi Micro Hei` as the first font family, which will fail on systems without that font installed.

13. **`h5ad_serialization.py` is dead code**: This module provides serialization utilities but is never imported by any module in the codebase. The CLI and scanpy API handle serialization inline instead.

14. **`adata.obsp['distances']` is misnamed**: The CLI Stage 1 stores the diffusion operator P (a transition matrix) under the key `distances` in `adata.obsp`, which is misleading — it's not a distance matrix.

15. **Parameter naming inconsistency**: `HybridPotentia` and the CLI use `n_spectral_features`; `SpectralDynamicsExtractor` and `scanpy_api.potentia()` use `n_spectral_decomposition_features`. `HybridPotentia.run()` translates between them internally.
