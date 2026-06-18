#!/usr/bin/env python3
"""
Extract Potentia embedding matrix and save as TSV file.

This script reads a Potentia analysis result from an H5AD file, extracts the 
X_potentia embedding matrix, and saves it as a tab-separated values (TSV) file.

Usage:
    python extract_potentia_embedding.py input.h5ad output.tsv

Example:
    python extract_potentia_embedding.py data_small_potentia.h5ad X_potentia.tsv
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
from pathlib import Path


def extract_potentia_embedding(h5ad_file: str, output_file: str = None, 
                              precision: int = 6) -> None:
    """
    Extract X_potentia embedding matrix from H5AD file and save as TSV.
    
    Parameters
    ----------
    h5ad_file : str
        Path to input H5AD file containing Potentia results
    output_file : str, optional
        Path to output TSV file. If None, uses input file name with .tsv extension
    precision : int, default=6
        Number of decimal places to keep in the output
    """
    
    # Validate input file
    if not os.path.exists(h5ad_file):
        raise FileNotFoundError(f"Input file not found: {h5ad_file}")
    
    # Generate output file name if not provided
    if output_file is None:
        input_path = Path(h5ad_file)
        output_file = input_path.parent / f"{input_path.stem}_X_potentia.tsv"
    
    print(f"Reading H5AD file: {h5ad_file}")
    
    # Read the H5AD file
    adata = sc.read_h5ad(h5ad_file)
    
    # Check if X_potentia embedding exists
    if 'X_potentia' not in adata.obsm:
        available_embeddings = list(adata.obsm.keys())
        raise ValueError(
            f"X_potentia embedding not found in {h5ad_file}.\n"
            f"Available embeddings: {available_embeddings}"
        )
    
    # Extract the embedding matrix
    X_potentia = adata.obsm['X_potentia']
    
    print(f"Extracted X_potentia matrix shape: {X_potentia.shape}")
    print(f"Number of cells: {X_potentia.shape[0]}")
    print(f"Number of embedding dimensions: {X_potentia.shape[1]}")
    
    # Create column names for the embedding dimensions
    column_names = [f'Potentia{i+1}' for i in range(X_potentia.shape[1])]
    
    # Create a DataFrame with cell barcodes as index
    if hasattr(adata, 'obs_names') and adata.obs_names is not None:
        index_names = adata.obs_names.tolist()
    else:
        # Generate default cell names if obs_names not available
        index_names = [f'cell_{i:06d}' for i in range(X_potentia.shape[0])]
    
    # Create DataFrame
    df = pd.DataFrame(X_potentia, index=index_names, columns=column_names)
    
    # Add cell barcodes as a column (useful for downstream analysis)
    df.insert(0, 'cell_barcode', df.index)
    
    # Save as TSV
    print(f"Saving to TSV file: {output_file}")
    df.to_csv(output_file, sep='\t', index=False, float_format=f'%.{precision}f')
    
    print("✓ Successfully saved X_potentia embedding as TSV")
    print(f"  File: {output_file}")
    print(f"  Dimensions: {df.shape[0]} cells × {df.shape[1]-1} embedding dimensions")
    
    # Print summary statistics
    print("\nSummary statistics:")
    for i, col in enumerate(column_names):
        values = X_potentia[:, i]
        print(f"  {col}: mean={values.mean():.4f}, std={values.std():.4f}, "
              f"range=[{values.min():.4f}, {values.max():.4f}]")


def list_available_embeddings(h5ad_file: str) -> None:
    """List all available embeddings in the H5AD file."""
    
    if not os.path.exists(h5ad_file):
        raise FileNotFoundError(f"File not found: {h5ad_file}")
    
    adata = sc.read_h5ad(h5ad_file)
    
    print(f"\nAvailable embeddings in {h5ad_file}:")
    for key in adata.obsm.keys():
        shape = adata.obsm[key].shape
        print(f"  {key}: {shape[0]} cells × {shape[1]} dimensions")
    
    # Also print available observations
    print("\nAvailable cell metadata (obs):")
    for col in adata.obs.columns:
        dtype = adata.obs[col].dtype
        print(f"  {col}: {dtype}")


def main():
    """Main function to handle command line arguments."""
    
    parser = argparse.ArgumentParser(
        description='Extract Potentia embedding matrix from H5AD file and save as TSV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract X_potentia embedding and save as TSV
  python extract_potentia_embedding.py results.h5ad X_potentia.tsv
  
  # List available embeddings in a file
  python extract_potentia_embedding.py results.h5ad --list
  
  # Extract with custom precision
  python extract_potentia_embedding.py results.h5ad output.tsv --precision 8
        """
    )
    
    parser.add_argument('input', help='Input H5AD file containing Potentia results')
    parser.add_argument('output', nargs='?', help='Output TSV file (optional)')
    parser.add_argument('--list', action='store_true', 
                       help='List available embeddings instead of extracting')
    parser.add_argument('--precision', type=int, default=6,
                       help='Number of decimal places (default: 6)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    try:
        if args.list:
            list_available_embeddings(args.input)
        else:
            extract_potentia_embedding(
                h5ad_file=args.input,
                output_file=args.output,
                precision=args.precision
            )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
