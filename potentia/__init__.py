"""
Potentia: A computational framework for inferring cell state dynamics
from single-cell transcriptomics via spectral decomposition.

This package implements the Potentia algorithm which reconstructs dynamic
evolution processes from static gene expression data through three stages:
1. Multi-scale topological graph construction
2. Spectral dynamics information extraction
3. Predictive potential distance embedding
"""

__version__ = "0.1.0"
__author__ = "Potentia Development Team"

from . import core
from . import integration

# Import main API function
from .integration.scanpy_api import potentia

__all__ = [
    "core",
    "integration",
    "potentia",
]
