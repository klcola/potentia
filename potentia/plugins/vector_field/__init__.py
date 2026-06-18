"""
Vector field computation plugin for Potentia.

This plugin computes vector field in embedding space using two methods:
- reestimate: Re-estimate vector field from potential in embedding space
- project: Project original vector field onto embedding space using local Jacobian
"""

from .plugin import setup_parser, run

__all__ = ['setup_parser', 'run']
