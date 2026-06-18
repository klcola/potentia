"""
Scanpy integration module for Potentia algorithm.
"""

import scanpy as sc
import numpy as np
from typing import Optional, Dict

class ScanpyDataPreprocessor:
    """Preprocess data using Scanpy ecosystem."""
    
    def __init__(self):
        self.default_params = {
            'min_genes': 200,
            'min_cells': 3,
            'target_sum': 10000,
            'n_top_genes': 2000,
            'n_pcs': 50
        }
    
    def preprocess(self, adata, **kwargs):
        """Standard Scanpy preprocessing pipeline."""
        params = {**self.default_params, **kwargs}
        
        # Quality control
        sc.pp.filter_cells(adata, min_genes=params['min_genes'])
        sc.pp.filter_genes(adata, min_cells=params['min_cells'])
        
        # Normalization
        sc.pp.normalize_total(adata, target_sum=params['target_sum'])
        sc.pp.log1p(adata)
        
        # Highly variable genes
        sc.pp.highly_variable_genes(adata, n_top_genes=params['n_top_genes'])
        
        # PCA
        sc.pp.pca(adata, n_comps=params['n_pcs'])
        
        return adata