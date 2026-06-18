#!/usr/bin/env python3
"""
Batch extract multiple embeddings from H5AD files.

This script can extract multiple embedding matrices from one or more H5AD files
and save them as TSV files.

Usage:
    python batch_extract.py file1.h5ad file2.h5ad ...
    python batch_extract.py --pattern "*_potentia.h5ad"

Example:
    python batch_extract.py results1.h5ad results2.h5ad
    python batch_extract.py --pattern "experiment_*.h5ad" --embeddings X_potentia,X_pca
"""

import sys
import os
import glob
import argparse
import pandas as pd
import scanpy as sc
from pathlib import Path


def extract_embeddings(h5ad_file: str, embeddings: list, output_dir: str = None) -> dict:
    """
    Extract specified embeddings from H5AD file.
    
    Parameters
    ----------
    h5ad_file : str
        Path to H5AD file
    embeddings : list
        List of embedding names to extract (e.g., ['X_potentia', 'X_pca'])
    output_dir : str, optional
        Output directory for TSV files
    
    Returns
    -------
    dict
        Dictionary with extracted embeddings as DataFrames
    """
    
    if output_dir is None:
        output_dir = Path(h5ad_file).parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
    
    print(f"\nProcessing: {h5ad_file}")
    
    try:
        adata = sc.read_h5ad(h5ad_file)
    except Exception as e:
        print(f"  ✗ Error reading file: {e}")
        return {}
    
    available_embeddings = list(adata.obsm.keys())
    print(f"  Available embeddings: {available_embeddings}")
    
    results = {}
    
    for embedding_name in embeddings:
        if embedding_name not in adata.obsm:
            print(f"  ✗ Embedding '{embedding_name}' not found")
            continue
        
        # Extract embedding matrix
        embedding_matrix = adata.obsm[embedding_name]
        n_cells, n_dims = embedding_matrix.shape
        
        print(f"  ✓ {embedding_name}: {n_cells} cells × {n_dims} dimensions")
        
        # Create column names
        columns = [f'PC{i+1}' for i in range(n_dims)]
        
        # Get cell names
        if hasattr(adata, 'obs_names') and adata.obs_names is not None:
            cell_names = adata.obs_names.tolist()
        else:
            cell_names = [f'cell_{i:06d}' for i in range(n_cells)]
        
        # Create DataFrame
        df = pd.DataFrame(embedding_matrix, columns=columns, index=cell_names)
        df.index.name = 'cell_barcode'
        
        # Save as TSV
        base_name = Path(h5ad_file).stem
        output_file = output_dir / f"{base_name}_{embedding_name}.tsv"
        
        df.to_csv(output_file, sep='\t', float_format='%.6f')
        print(f"    Saved: {output_file}")
        
        results[embedding_name] = df
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Batch extract embeddings from H5AD files')
    
    parser.add_argument('files', nargs='*', help='H5AD files to process')
    parser.add_argument('--pattern', help='File pattern (e.g., "*_potentia.h5ad")')
    parser.add_argument('--embeddings', default='X_potentia',
                       help='Comma-separated list of embeddings to extract (default: X_potentia)')
    parser.add_argument('--output-dir', '-o', help='Output directory')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    # Get list of files
    files = args.files
    
    if args.pattern:
        pattern_files = glob.glob(args.pattern)
        files.extend(pattern_files)
    
    if not files:
        print("No files specified. Use --help for usage information.")
        sys.exit(1)
    
    # Parse embeddings list
    embeddings = [e.strip() for e in args.embeddings.split(',')]
    
    print(f"Processing {len(files)} files")
    print(f"Extracting embeddings: {embeddings}")
    
    # Process each file
    for file_path in files:
        if not os.path.exists(file_path):
            print(f"✗ File not found: {file_path}")
            continue
        
        extract_embeddings(file_path, embeddings, args.output_dir)
    
    print("\n✓ Batch extraction completed!")


if __name__ == "__main__":
    main()