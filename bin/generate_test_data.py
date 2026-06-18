#!/usr/bin/env python3
"""
Generate test data for Potentia algorithm testing.
Creates a synthetic single-cell dataset with 20,000 cells and 5,000 genes.
"""

import numpy as np
import scanpy as sc
import pandas as pd
from scipy import sparse
import os


def create_synthetic_trajectory(n_cells=20000, n_genes=5000):
    """
    Create a synthetic single-cell dataset with branching trajectory.
    
    Parameters
    ----------
    n_cells : int
        Number of cells to generate
    n_genes : int
        Number of genes to generate
        
    Returns
    -------
    adata : AnnData
        Synthetic single-cell dataset
    """
    
    print(f"Generating synthetic dataset with {n_cells} cells and {n_genes} genes...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create synthetic gene names
    gene_names = [f'Gene_{i:04d}' for i in range(n_genes)]
    
    # Create cell names
    cell_names = [f'Cell_{i:06d}' for i in range(n_cells)]
    
    # Create branching trajectory structure
    # We'll create a branching trajectory with 3 main branches
    
    # 1. Create pseudotime values
    pseudotime = np.random.uniform(0, 1, n_cells)
    
    # 2. Create branch assignments
    # Cells are assigned to one of three branches based on pseudotime
    branch_probs = np.zeros((n_cells, 3))
    
    for i in range(n_cells):
        t = pseudotime[i]
        if t < 0.3:
            # Early cells - mostly undifferentiated
            branch_probs[i] = [0.8, 0.1, 0.1]
        elif t < 0.6:
            # Middle cells - branching
            branch_probs[i] = [0.2, 0.4, 0.4]
        else:
            # Late cells - differentiated
            if np.random.random() < 0.5:
                branch_probs[i] = [0.1, 0.8, 0.1]
            else:
                branch_probs[i] = [0.1, 0.1, 0.8]
    
    # Assign cells to branches
    branch_assignments = np.argmax(branch_probs, axis=1)
    
    # 3. Create gene expression matrix
    # We'll create genes with different expression patterns:
    # - Housekeeping genes (constant expression)
    # - Pseudotime-correlated genes
    # - Branch-specific genes
    # - Random noise genes
    
    expression_matrix = np.zeros((n_cells, n_genes))
    
    # Housekeeping genes (first 10%)
    n_housekeeping = int(n_genes * 0.1)
    for i in range(n_housekeeping):
        base_level = np.random.lognormal(3, 0.5)
        expression_matrix[:, i] = np.random.lognormal(base_level, 0.3, n_cells)
    
    # Pseudotime-correlated genes (next 20%)
    n_pseudotime_genes = int(n_genes * 0.2)
    for i in range(n_housekeeping, n_housekeeping + n_pseudotime_genes):
        # Some genes increase with pseudotime, some decrease
        if np.random.random() < 0.5:
            # Increasing genes
            base_level = 2 + 3 * pseudotime
        else:
            # Decreasing genes
            base_level = 5 - 3 * pseudotime
        
        expression_matrix[:, i] = np.random.lognormal(base_level, 0.5, n_cells)
    
    # Branch-specific genes (next 30%)
    n_branch_genes = int(n_genes * 0.3)
    for i in range(n_housekeeping + n_pseudotime_genes, 
                   n_housekeeping + n_pseudotime_genes + n_branch_genes):
        # Each gene is specific to one branch
        branch_idx = np.random.randint(0, 3)
        base_level = np.where(branch_assignments == branch_idx, 4, 1)
        expression_matrix[:, i] = np.random.lognormal(base_level, 0.4, n_cells)
    
    # Random noise genes (remaining 40%)
    n_noise_genes = n_genes - (n_housekeeping + n_pseudotime_genes + n_branch_genes)
    for i in range(n_genes - n_noise_genes, n_genes):
        expression_matrix[:, i] = np.random.lognormal(2, 1, n_cells)
    
    # 4. Add some zeros to simulate dropout
    dropout_mask = np.random.random(expression_matrix.shape) < 0.1  # 10% dropout rate
    expression_matrix[dropout_mask] = 0
    
    # 5. Create AnnData object
    adata = sc.AnnData(
        X=sparse.csr_matrix(expression_matrix),  # Use sparse matrix to save memory
        obs=pd.DataFrame({
            'pseudotime': pseudotime,
            'branch': branch_assignments,
            'cell_type': [f'Branch_{b}' for b in branch_assignments]
        }, index=cell_names),
        var=pd.DataFrame({
            'gene_name': gene_names,
            'highly_variable': False
        }, index=gene_names)
    )
    
    # 6. Add some metadata
    adata.uns['dataset_type'] = 'synthetic_branching'
    adata.uns['n_cells'] = n_cells
    adata.uns['n_genes'] = n_genes
    adata.uns['creation_date'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # 7. Run basic preprocessing to add PCA coordinates
    print("Running basic preprocessing...")
    
    # Normalize
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    
    # Select highly variable genes
    sc.pp.highly_variable_genes(adata, n_top_genes=2000)
    
    # PCA
    sc.pp.pca(adata, n_comps=50)
    
    print("Dataset generation completed!")
    
    return adata


def create_small_test_dataset():
    """Create a smaller dataset for quick testing."""
    return create_synthetic_trajectory(n_cells=2000, n_genes=1000)


def main():
    """Generate test datasets for Potentia."""
    
    # Create output directory if it doesn't exist
    os.makedirs('examples', exist_ok=True)
    
    # Generate the main test dataset (20k cells, 5k genes)
    print("=== Generating Main Test Dataset ===")
    adata_large = create_synthetic_trajectory(n_cells=20000, n_genes=5000)
    
    # Save the dataset
    output_file = 'examples/data.h5ad'
    adata_large.write_h5ad(output_file, compression='gzip')
    print(f"Large dataset saved to: {output_file}")
    
    # Generate a small test dataset for quick testing
    print("\n=== Generating Small Test Dataset ===")
    adata_small = create_small_test_dataset()
    
    # Save small dataset
    small_output_file = 'examples/data_small.h5ad'
    adata_small.write_h5ad(small_output_file, compression='gzip')
    print(f"Small dataset saved to: {small_output_file}")
    
    # Print dataset statistics
    print("\n=== Dataset Statistics ===")
    print(f"Large dataset: {adata_large.n_obs} cells, {adata_large.n_vars} genes")
    print(f"Small dataset: {adata_small.n_obs} cells, {adata_small.n_vars} genes")
    print(f"Memory usage (large): {adata_large.n_obs * adata_large.n_vars * 4 / 1e6:.1f} MB")
    
    # Create a simple test script
    test_script = """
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
"""
    
    with open('examples/test_potentia.py', 'w') as f:
        f.write(test_script)
    
    print("\n=== Quick Start Instructions ===")
    print("1. Test with small dataset (recommended for first run):")
    print("   python examples/test_potentia.py")
    print("\n2. Run Potentia using CLI (stage by stage):")
    print("   potentia stage1 examples/data.h5ad --output stage1.h5ad --preprocess")
    print("   potentia stage2 stage1.h5ad --output stage2.h5ad")
    print("   potentia stage3-proj-mds stage2.h5ad --output results.h5ad")
    print("\n3. Or use Python API:")
    print("   import scanpy as sc; import potentia as pt")
    print("   adata = sc.read_h5ad('examples/data.h5ad')")
    print("   pt.tl.potentia(adata)")


if __name__ == '__main__':
    main()