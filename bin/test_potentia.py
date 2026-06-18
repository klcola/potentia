
# Test script for Potentia
import scanpy as sc
import potentia as pt

# Load the test data
adata = sc.read_h5ad('examples/data_small.h5ad')

print(f"Loaded dataset: {adata.n_obs} cells, {adata.n_vars} genes")

# Run Potentia pipeline
print("Running Potentia...")
pt.tl.potentia(adata, n_slow_features=5, n_landmarks=1000)

print("Computing pseudotime...")
pt.tl.potentia_pseudotime(adata, method='spectral')

print("Analyzing branching structure...")
pt.tl.potentia_branching(adata, n_simulations=100)

print("Potentia analysis completed successfully!")
print("Results available in adata.obsm['X_potentia'] and adata.obs")
