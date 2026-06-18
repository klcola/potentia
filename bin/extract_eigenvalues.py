#!/usr/bin/env python3
"""
Extract eigenvalues from potentia h5ad file

This script extracts the eigenvalues list from an h5ad file that contains
potentia spectral analysis results. The eigenvalues are stored at:
adata.uns['potentia']['spectral_results']['eigenvalues']

Usage:
    python extract_eigenvalues.py --input input_file.h5ad [--output output.txt] [--as-list]

Examples:
    # Basic usage - print to console
    python extract_eigenvalues.py --input data_small_potentia.h5ad
    
    # Save to file
    python extract_eigenvalues.py --input data_small_potentia.h5ad --output eigenvalues.txt
    
    # Format as Python list for easy copying
    python extract_eigenvalues.py --input data_small_potentia.h5ad --as-list
"""

import argparse
import sys
import numpy as np
import json

def extract_eigenvalues(h5ad_file):
    """
    Extract eigenvalues from h5ad file
    
    Args:
        h5ad_file (str): Path to input h5ad file
        
    Returns:
        numpy.ndarray: Array of eigenvalues or None if not found
    """
    try:
        import anndata as ad
    except ImportError:
        print("Error: anndata package is required. Install with: pip install anndata")
        return None
    
    try:
        # Read the h5ad file
        adata = ad.read_h5ad(h5ad_file)
        
        # Check if potentia results exist
        if 'potentia' not in adata.uns:
            print(f"Error: 'potentia' not found in {h5ad_file}")
            return None
            
        if 'spectral_results' not in adata.uns['potentia']:
            print(f"Error: 'spectral_results' not found in potentia data")
            return None
            
        if 'eigenvalues' not in adata.uns['potentia']['spectral_results']:
            print(f"Error: 'eigenvalues' not found in spectral_results")
            return None
            
        # Extract eigenvalues
        eigenvalues = adata.uns['potentia']['spectral_results']['eigenvalues']
        
        print(f"Successfully extracted eigenvalues from {h5ad_file}")
        print(f"Eigenvalues shape: {eigenvalues.shape}")
        print(f"Number of eigenvalues: {len(eigenvalues)}")
        
        return eigenvalues
        
    except Exception as e:
        print(f"Error reading file {h5ad_file}: {str(e)}")
        return None

def save_eigenvalues(eigenvalues, output_file, as_list=False):
    """
    Save eigenvalues to a text file
    
    Args:
        eigenvalues (numpy.ndarray): Array of eigenvalues
        output_file (str): Path to output file
        as_list (bool): Whether to save as Python list format
    """
    try:
        if as_list:
            # Save as Python list
            with open(output_file, 'w') as f:
                f.write('[')
                for i, val in enumerate(eigenvalues):
                    if i > 0:
                        f.write(', ')
                    f.write(f'{val:.8f}')
                f.write(']')
        else:
            # Save as numpy array
            np.savetxt(output_file, eigenvalues, fmt='%.8f')
        
        print(f"Eigenvalues saved to {output_file}")
        
        # Also print first few eigenvalues
        print("\nFirst 10 eigenvalues:")
        for i, val in enumerate(eigenvalues[:10]):
            print(f"  {i}: {val:.8f}")
            
    except Exception as e:
        print(f"Error saving to {output_file}: {str(e)}")

def print_as_list(eigenvalues):
    """
    Print eigenvalues as Python list format
    
    Args:
        eigenvalues (numpy.ndarray): Array of eigenvalues
    """
    print("\nEigenvalues as Python list:")
    print("[" + ", ".join([f"{val:.8f}" for val in eigenvalues]) + "]")
    
    # Also provide shorter format for quick copying
    print("\nEigenvalues (short format):")
    print("[" + ", ".join([f"{val:.4f}" for val in eigenvalues]) + "]")

def main():
    parser = argparse.ArgumentParser(description='Extract eigenvalues from potentia h5ad file')
    parser.add_argument('--input', '-i', required=True, help='Input h5ad file path')
    parser.add_argument('--output', '-o', help='Output text file path (optional)')
    parser.add_argument('--as-list', action='store_true', help='Format output as Python list')
    
    args = parser.parse_args()
    
    # Extract eigenvalues
    eigenvalues = extract_eigenvalues(args.input)
    
    if eigenvalues is None:
        sys.exit(1)
    
    # Print eigenvalues to console
    print("\nAll eigenvalues:")
    for i, val in enumerate(eigenvalues):
        print(f"  {i}: {val:.8f}")
    
    # Save to file if specified
    if args.output:
        save_eigenvalues(eigenvalues, args.output, as_list=args.as_list)
    elif args.as_list:
        print_as_list(eigenvalues)
    
    return eigenvalues

if __name__ == "__main__":
    eigenvalues = main()