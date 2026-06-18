"""
Stage 3: Embedding methods for Potentia algorithm.

This package provides multiple embedding strategies:
- original: Original spectral potential distance embedding
- proj_mds: Projective Landmark MDS embedding
- proj_kernel: Projective kernel spectral embedding
"""

from .base import Stage3Embedding
from .original import OriginalEmbedding
from .proj_mds import ProjectiveMDS
from .proj_kernel import ProjectiveKernel


__all__ = [
    'Stage3Embedding',
    'OriginalEmbedding',
    'ProjectiveMDS',
    'ProjectiveKernel',
]


def get_embedding_method(method: str, **kwargs):
    """
    Get embedding method by name.

    Parameters
    ----------
    method : str
        Method name: 'original', 'proj_mds', or 'proj_kernel'.
    **kwargs
        Arguments passed to the embedding class constructor.

    Returns
    -------
    embedding : Stage3Embedding
        Embedding method instance.
    """
    methods = {
        'original': OriginalEmbedding,
        'proj_mds': ProjectiveMDS,
        'proj_kernel': ProjectiveKernel,
    }

    if method not in methods:
        raise ValueError(f"Unknown embedding method: {method}. "
                        f"Available: {list(methods.keys())}")

    return methods[method](**kwargs)
