"""
Embedding visualization plugin for Potentia.

This plugin provides visualization of Potentia embeddings with various
coloring options based on cell metadata and gene expression.

Usage:
    potentia plugin embedding input.h5ad --color celltype --save plot.png
    potentia plugin embedding input.h5ad --obsm-key X_potentia --color gene_name --save plot.png
"""

from .plugin import setup_parser, run

__all__ = ['setup_parser', 'run']
