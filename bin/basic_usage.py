"""
Basic usage example for Potentia algorithm.
"""

import scanpy as sc
import potentia

# Load example data
print("Loading PBMC3K dataset...")
adata = sc.datasets.pbmc3k()

# Preprocess data
print("Preprocessing data...")
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata)

# Run Potentia
print("Running Potentia algorithm...")
potentia.potentia(adata, n_neighbors=30, n_slow_features=10, diffusion_time=10)

# Compute pseudotime
print("Computing pseudotime...")
potentia.potentia_pseudotime(adata)

# Visualize results
print("Creating visualizations...")
sc.pl.embedding(adata, basis='potentia', color='louvain', title='Potentia Embedding (Clusters)')
sc.pl.embedding(adata, basis='potentia', color='potentia_pseudotime', title='Potentia Pseudotime')

print("Example completed successfully!")