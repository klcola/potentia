"""
Core algorithm implementation for Potentia.

This module contains the three main stages of the Potentia algorithm:
1. Stage 1: Multi-scale topological graph construction
2. Stage 2: Spectral dynamics information extraction
3. Stage 3: Predictive potential distance embedding (multiple methods)
"""

from .stage1_graph import GraphBuilder, build_diffusion_operator
from .stage2_spectral import SpectralDynamicsExtractor, extract_spectral_dynamics
from .stage3 import (
    Stage3Embedding,
    OriginalEmbedding,
    ProjectiveMDS,
    ProjectiveKernel,
    get_embedding_method,
)
from .hybrid_compute import HybridPotentia, MemoryManager


__all__ = [
    # Stage 1
    "GraphBuilder",
    "build_diffusion_operator",
    # Stage 2
    "SpectralDynamicsExtractor",
    "extract_spectral_dynamics",
    # Stage 3
    "Stage3Embedding",
    "OriginalEmbedding",
    "ProjectiveMDS",
    "ProjectiveKernel",
    "get_embedding_method",
    # Orchestrator
    "HybridPotentia",
    "MemoryManager",
]
