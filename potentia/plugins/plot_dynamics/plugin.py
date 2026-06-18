#!/usr/bin/env python3
"""
Plot dynamics plugin for Potentia.
Produces publication-quality figures combining scatter, arrows, streamlines,
contours, and heatmaps of potential and vector fields in embedding space.
"""

import argparse
import logging
import numpy as np
import matplotlib.pyplot as plt
import scanpy as sc
import pandas as pd
from .core import plot_dynamics

logger = logging.getLogger(__name__)


def setup_parser(parser):
    """
    Configure argument parser for the plugin.
    """
    # Required arguments
    parser.add_argument('input', help='Input h5ad file containing Potentia results')
    parser.add_argument('--output', required=True, help='Output image file path')

    # Data selection
    parser.add_argument('--obsm-key', default='X_potentia_original',
                        help='Key in adata.obsm for embedding coordinates (must be 2D)')
    parser.add_argument('--vectorfield-key', default='X_potentia_vector_field',
                        help='Key in adata.obsm for vector field in embedding space')
    parser.add_argument('--potential-key', default='potential',
                        help='Column in adata.obs for potential values')
    parser.add_argument('--color', default=None,
                        help='Column in adata.obs or gene name to color scatter points')
    parser.add_argument('--subsample', type=int, default=0,
                        help='Randomly subsample to this many cells (0 = all)')

    # Plot elements
    parser.add_argument('--elements', nargs='+',
                        choices=['scatter', 'arrows', 'stream', 'contours', 'heatmap'],
                        default=['scatter'],
                        help='Visual elements to include (order: heatmap, contours, scatter, stream, arrows)')

    # Figure settings
    parser.add_argument('--figsize', type=float, nargs=2, default=(8, 6),
                        help='Figure size in inches (width height)')
    parser.add_argument('--dpi', type=int, default=300,
                        help='Output resolution (dots per inch)')
    parser.add_argument('--title', default='', help='Plot title')
    parser.add_argument('--no-axis', action='store_true',
                        help='Hide axes completely')
    parser.add_argument('--axis-off', action='store_true',
                        help='Hide axis ticks and labels but keep frame')
    parser.add_argument('--save-format', default='png', choices=['png', 'pdf', 'svg'],
                        help='Output image format')

    # Scatter parameters
    parser.add_argument('--scatter-size', type=float, default=1.0,
                        help='Marker size for scatter')
    parser.add_argument('--scatter-alpha', type=float, default=0.5,
                        help='Marker transparency')
    parser.add_argument('--scatter-colormap', default='viridis',
                        help='Colormap for continuous coloring')
    parser.add_argument('--scatter-categorical-palette', default='tab10',
                        help='Palette for categorical coloring (e.g., tab10, Set3)')
    parser.add_argument('--scatter-edgecolor', default='none',
                        help='Edge color for markers')
    parser.add_argument('--scatter-rasterized', action='store_true', default=True,
                        help='Rasterize scatter points (helps with large datasets)')

    # Arrow parameters
    parser.add_argument('--arrow-scale', type=float, default=None,
                        help='Arrow length scaling (quiver scale); if auto-scale is on, this is ignored')
    parser.add_argument('--arrow-auto-scale', action='store_true', default=True,
                        help='Automatically determine arrow scale to avoid arrows exceeding plot bounds')
    parser.add_argument('--arrow-width', type=float, default=0.005,
                        help='Arrow shaft width')
    parser.add_argument('--arrow-color', default='black',
                        help="Arrow color; use 'magnitude' to color by vector magnitude")
    parser.add_argument('--arrow-alpha', type=float, default=0.8,
                        help='Arrow transparency')
    parser.add_argument('--arrow-subsample', type=int, default=2000,
                        help='Number of arrows to plot (0 = all)')
    parser.add_argument('--arrow-max-length-ratio', type=float, default=0.05,
                        help='Maximum arrow length as fraction of plot span (used with auto-scale)')

    # Streamline parameters
    parser.add_argument('--stream-density', type=float, default=1.5,
                        help='Streamline density')
    parser.add_argument('--stream-linewidth', type=float, default=1.0,
                        help='Streamline line width')
    parser.add_argument('--stream-color', default='blue',
                        help="Streamline color; use 'magnitude' to color by magnitude")
    parser.add_argument('--stream-arrowsize', type=float, default=1.0,
                        help='Size of arrows on streamlines (0 = no arrows)')
    parser.add_argument('--stream-grid-res', type=int, default=100,
                        help='Grid resolution for streamline interpolation')

    # Contour parameters
    parser.add_argument('--contour-levels', type=int, default=15,
                        help='Number of contour levels')
    parser.add_argument('--contour-colormap', default='plasma',
                        help='Colormap for contour lines/fill')
    parser.add_argument('--contour-linewidths', type=float, default=1.0,
                        help='Contour line width')
    parser.add_argument('--contour-alpha', type=float, default=0.7,
                        help='Contour transparency')
    parser.add_argument('--contour-fill', action='store_true',
                        help='Use filled contours (contourf) instead of lines')
    parser.add_argument('--contour-grid-res', type=int, default=100,
                        help='Grid resolution for contour interpolation')

    # Heatmap parameters
    parser.add_argument('--heatmap-colormap', default='coolwarm',
                        help='Colormap for heatmap')
    parser.add_argument('--heatmap-alpha', type=float, default=0.6,
                        help='Heatmap transparency')
    parser.add_argument('--heatmap-grid-res', type=int, default=100,
                        help='Grid resolution for heatmap interpolation')
    parser.add_argument('--heatmap-field', default='potential',
                        choices=['potential', 'vector_magnitude'],
                        help='Field to display in heatmap')

    # Legend/colorbar
    parser.add_argument('--legend', action='store_true', default=True,
                        help='Show legend for categorical coloring')
    parser.add_argument('--legend-loc', default='upper right',
                        help='Location of legend (matplotlib location string, or "outside")')
    parser.add_argument('--colorbar', action='store_true', default=True,
                        help='Show colorbar for continuous coloring')
    parser.add_argument('--colorbar-loc', default='right',
                        help='Location of colorbar: "right", "left", "top", "bottom", or "outside"')
    parser.add_argument('--colorbar-label', default='',
                        help='Label for colorbar')

    # Misc
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed progress information')

    return parser


def run(adata, args):
    """
    Main entry point for the plugin.
    """
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    else:
        logging.basicConfig(level=logging.WARNING)

    logger.info("Starting plot_dynamics plugin")

    # --- Data extraction ---
    # Embedding coordinates (must be 2D)
    if args.obsm_key not in adata.obsm:
        raise KeyError(f"Embedding key '{args.obsm_key}' not found in adata.obsm")
    Y = adata.obsm[args.obsm_key]
    if Y.shape[1] != 2:
        raise ValueError(f"Embedding must be 2D, got shape {Y.shape}")
    Y = Y.astype(np.float64)

    n_cells = Y.shape[0]
    logger.info(f"Loaded {n_cells} cells from {args.obsm_key}")

    # Vector field (if needed)
    need_vf = any(e in args.elements for e in ['arrows', 'stream'])
    if need_vf:
        if args.vectorfield_key not in adata.obsm:
            raise KeyError(f"Vector field key '{args.vectorfield_key}' not found")
        V = adata.obsm[args.vectorfield_key]
        if V.shape != (n_cells, 2):
            raise ValueError(f"Vector field shape mismatch: expected {(n_cells,2)}, got {V.shape}")
        V = V.astype(np.float64)
    else:
        V = None

    # Potential (if needed)
    need_pot = any(e in args.elements for e in ['contours', 'heatmap'])
    if need_pot:
        if args.potential_key not in adata.obs:
            raise KeyError(f"Potential key '{args.potential_key}' not found in adata.obs")
        U = adata.obs[args.potential_key].values.astype(np.float64)
    else:
        U = None

    # Color values (if scatter is included)
    color_values = None
    color_is_categorical = False
    if 'scatter' in args.elements:
        if args.color is None:
            # Default to potential if available, else None (use uniform color)
            if U is not None:
                color_values = U
                color_is_categorical = False
                logger.info("No --color specified; using potential for coloring")
            else:
                color_values = None
        else:
            # Determine if color is gene or obs column
            if args.color in adata.var_names:
                # Gene expression
                gene_idx = list(adata.var_names).index(args.color)
                color_values = adata.X[:, gene_idx]
                if hasattr(color_values, 'toarray'):  # sparse matrix
                    color_values = color_values.toarray().flatten()
                color_is_categorical = False
                logger.info(f"Coloring by gene expression: {args.color}")
            elif args.color in adata.obs.columns:
                # Obs column
                col = adata.obs[args.color]
                if pd.api.types.is_categorical_dtype(col) or col.dtype == 'object':
                    # Categorical
                    color_values = col.astype('category')
                    color_is_categorical = True
                else:
                    color_values = col.values.astype(np.float64)
                    color_is_categorical = False
                logger.info(f"Coloring by obs column: {args.color}")
            else:
                raise ValueError(f"Color key '{args.color}' not found in adata.var_names or adata.obs")

    # --- Subsampling ---
    if args.subsample and args.subsample < n_cells:
        rng = np.random.default_rng(42)  # for reproducibility
        idx = rng.choice(n_cells, args.subsample, replace=False)
        Y = Y[idx]
        if V is not None:
            V = V[idx]
        if U is not None:
            U = U[idx]
        if color_values is not None:
            if color_is_categorical:
                color_values = color_values.iloc[idx]
            else:
                color_values = color_values[idx]
        logger.info(f"Subsampled to {args.subsample} cells")
        n_cells = args.subsample

    # --- Setup figure ---
    fig, ax = plt.subplots(figsize=args.figsize, dpi=args.dpi)
    if args.no_axis:
        ax.set_axis_off()
    elif args.axis_off:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)

    # --- Compute plot bounds (used for auto-scaling) ---
    bounds = (Y[:,0].min(), Y[:,0].max(), Y[:,1].min(), Y[:,1].max())

    # --- Call core plotting function ---
    cbar, legend = plot_dynamics(
        ax=ax,
        Y=Y,
        V=V,
        U=U,
        color_values=color_values,
        color_is_categorical=color_is_categorical,
        elements=args.elements,
        bounds=bounds,
        args=args
    )

    # --- Title ---
    if args.title:
        ax.set_title(args.title)

    # --- Colorbar placement ---
    if cbar is not None and args.colorbar:
        label = args.colorbar_label or args.color or 'value'
        if args.colorbar_loc == 'outside':
            # Place colorbar outside to the right
            fig.colorbar(cbar, ax=ax, label=label, location='right', pad=0.1)
        else:
            fig.colorbar(cbar, ax=ax, label=label, location=args.colorbar_loc)

    # --- Legend placement ---
    if legend is not None and args.legend:
        if args.legend_loc == 'outside':
            # Place legend outside to the right
            ax.legend(handles=legend, loc='upper left', bbox_to_anchor=(1.05, 1),
                      frameon=True, fancybox=True, shadow=True)
        else:
            ax.legend(handles=legend, loc=args.legend_loc,
                      frameon=True, fancybox=True, shadow=True)

    # --- Save figure ---
    plt.savefig(args.output, dpi=args.dpi, bbox_inches='tight', format=args.save_format)
    logger.info(f"Figure saved to {args.output}")
    plt.close(fig)
