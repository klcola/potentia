"""
Vector field evaluation plugin for Potentia.

This plugin provides comprehensive evaluation of vector field quality,
comparing PCA space and 2D embedding space vector fields.

Usage:
    potentia plugin vector_field_evaluation input.h5ad --output_dir ./evaluation_results/
"""

from .plugin import setup_parser, run

__all__ = ['setup_parser', 'run']
