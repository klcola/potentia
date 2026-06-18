#!/usr/bin/env python3
"""
Simple script to extract X_potentia embedding from H5AD file.

Usage:
    python simple_extract.py input.h5ad [output.tsv]

Example:
    python simple_extract.py data.h5ad X_potentia.tsv
"""

import sys
import os
import pandas as pd
import scanpy as sc


def main():
    if len(sys.argv) < 2:
        print("Usage: python simple_extract.py input.h5ad [output.tsv]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    else:
        # Use input file name with .tsv extension
        base_name = os.path.splitext(input_file)[0]
        output_file = f"{base_name}_X_potentia.tsv"
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found")
        sys.exit(1)
    
    try:
        print(f"Reading {input_file}...")
        adata = sc.read_h5ad(input_file)
        
        # Check if X_potentia exists
        if 'X_potentia' not in adata.obsm:
            print("Error: X_potentia embedding not found in the file")
            print("Available embeddings:", list(adata.obsm.keys()))
            sys.exit(1)
        
        # Extract embedding
        X_potentia = adata.obsm['X_potentia']
        n_cells, n_dims = X_potentia.shape
        
        print(f"Extracted X_potentia: {n_cells} cells × {n_dims} dimensions")
        
        # Create column names
        columns = ['cell_barcode'] + [f'PC{i+1}' for i in range(n_dims)]
        
        # Get cell names
        if hasattr(adata, 'obs_names') and adata.obs_names is not None:
            cell_names = adata.obs_names.tolist()
        else:
            cell_names = [f'cell_{i}' for i in range(n_cells)]
        
        # Create DataFrame
        df = pd.DataFrame(X_potentia, columns=columns[1:])
        df.insert(0, 'cell_barcode', cell_names)
        
        # Save as TSV
        print(f"Saving to {output_file}...")
        df.to_csv(output_file, sep='\t', index=False)
        
        print("✓ Success!")
        print(f"File saved: {output_file}")
        
        # Show first few rows
        print("\nFirst 5 rows:")
        print(df.head())
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()