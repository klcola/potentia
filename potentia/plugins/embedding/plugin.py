"""
Embedding visualization plugin for Potentia.

This plugin provides visualization of Potentia embeddings with various
coloring options based on cell metadata and gene expression.
"""

# Set backend correctly - ensure it is set before importing pyplot
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for better performance
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Optional
import os

plt.rcParams['font.family'].insert(0,'WenQuanYi Micro Hei')
plt.rcParams['axes.unicode_minus'] = False  # Display minus signs correctly

def setup_parser(parser):
    """Setup argument parser for this plugin."""
    parser.add_argument('input', help='Input AnnData file (.h5ad)')
    parser.add_argument('--obsm-key', default='X_potentia',
                       help='Key in adata.obsm for embedding coordinates (default: X_potentia)')
    parser.add_argument('--color', required=True,
                       help='Color by: obs column name or gene name')
    parser.add_argument('--color-type', default='categorical',
                       choices=['categorical', 'continuous', 'auto'],
                       help='Color type: categorical, continuous, or auto-detect (default: categorical)')
    parser.add_argument('--save', required=True,
                       help='Output file path for saving the plot')
    parser.add_argument('--figsize', default='10,8',
                       help='Figure size (width,height) in inches, comma-separated (default: 10,8)')
    parser.add_argument('--point-size', type=float, default=5,
                       help='Point size for scatter plot (default: 5)')
    parser.add_argument('--alpha', type=float, default=0.7,
                       help='Point transparency (default: 0.7)')
    parser.add_argument('--colormap', default='tab20',
                       help='Colormap for coloring (default: tab20 for categorical, viridis for continuous)')
    parser.add_argument('--title', help='Custom plot title')
    parser.add_argument('--dpi', type=int, default=300,
                       help='DPI for output image (default: 300)')
    parser.add_argument('--max-categories', type=int, default=20,
                       help='Maximum number of categories to display (default: 20)')
    parser.add_argument('--legend-loc', default='best',
                       help='Legend location (default: best)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')


def run(adata, args):
    """
    Create embedding visualization plot.

    Parameters
    ----------
    adata : AnnData
        AnnData object with embedding results
    args : argparse.Namespace
        Parsed command line arguments
    """
    # Import scanpy for loading if needed
    import scanpy as sc
    from pathlib import Path

    # Load data if adata is a file path
    if isinstance(adata, str):
        if getattr(args, 'verbose', False):
            print(f"Loading data from {adata}...")
        adata = sc.read_h5ad(adata)

    # Validate input file exists
    if hasattr(args, 'input'):
        input_path = Path(args.input)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {args.input}")

    # Extract parameters from args
    obsm_key = args.obsm_key
    color = args.color
    color_type = args.color_type
    save = args.save
    figsize = args.figsize
    point_size = args.point_size
    alpha = args.alpha
    colormap = args.colormap
    title = args.title
    dpi = args.dpi
    max_categories = getattr(args, 'max_categories', 20)
    legend_loc = getattr(args, 'legend_loc', 'best')
    verbose = getattr(args, 'verbose', False)

    # Ensure parameter types are correct (handle possible string passing issues)
    try:
        dpi = int(dpi)
    except (ValueError, TypeError):
        print(f"Warning: DPI value '{dpi}' is not a valid integer, using default 300")
        dpi = 300

    # Validate parameter validity
    if dpi < 50 or dpi > 1000:
        print(f"Warning: DPI value {dpi} unusual, using default 300")
        dpi = 300

    # Check if embedding exists
    if obsm_key not in adata.obsm:
        available_keys = list(adata.obsm.keys())
        raise ValueError(f"Embedding key '{obsm_key}' not found. Available keys: {available_keys}")

    embedding = adata.obsm[obsm_key]

    # Parse figsize string to list of floats
    try:
        figsize_parsed = [float(x.strip()) for x in figsize.split(',')]
        if len(figsize_parsed) != 2:
            raise ValueError("figsize must contain exactly two numbers separated by comma")
    except (ValueError, AttributeError) as e:
        raise ValueError(f"Invalid figsize format: {figsize}. Expected format: 'width,height'")

    # Ensure numeric types for point_size and alpha
    try:
        point_size = float(point_size)
        alpha = float(alpha)
        dpi = int(dpi)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid numeric parameter: {e}")

    # Determine coloring type and get color values
    color_values, final_color_type = _get_color_values(adata, color, color_type)

    # Print parameters being used
    print(f"Color type: {final_color_type}")
    print(f"Colormap: {colormap}")
    if verbose:
        print(f"Creating plot with {len(embedding)} cells...")

    # Create the plot
    fig = _create_embedding_plot(embedding, color_values, final_color_type, color,
                                figsize_parsed, point_size, alpha, colormap, title,
                                max_categories, legend_loc)

    # Optimize save process - use a simple and reliable approach
    os.makedirs(os.path.dirname(save) if os.path.dirname(save) else '.', exist_ok=True)

    try:
        # Simplify save parameters to avoid potential conflicts
        fig.savefig(save, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close(fig)

        # Verify file was successfully created
        if os.path.exists(save):
            file_size = os.path.getsize(save) / (1024 * 1024)
            print(f"Embedding plot saved to: {save}")
            print(f"Image size: {file_size:.2f} MB")
        else:
            raise RuntimeError("Failed to create output file")

    except Exception as e:
        print(f"Error saving plot: {e}")
        plt.close(fig)  # Ensure cleanup
        raise

    # Plot plugins should return None to prevent CLI from overwriting image files
    return None


def _get_color_values(adata, color: str, color_type: str = 'categorical'):
    """
    Extract color values from AnnData object.

    Parameters
    ----------
    adata : AnnData
        AnnData object
    color : str
        Color variable name (obs column or gene name)
    color_type : str
        'categorical', 'continuous', or 'auto'

    Returns
    -------
    color_values : array-like
        Values to use for coloring
    final_color_type : str
        Final color type used ('categorical' or 'continuous')
    """
    color_data = None
    auto_type = None

    # Check if color is a gene name
    if color in adata.var_names:
        # Get gene expression
        if hasattr(adata.X, 'toarray'):
            expression = adata.X.toarray()[:, adata.var_names.get_loc(color)]
        else:
            expression = adata.X[:, adata.var_names.get_loc(color)]
        color_data = expression
        auto_type = 'continuous'

    # Check if color is an obs column
    elif color in adata.obs.columns:
        color_data = adata.obs[color]

        # Auto-detect type
        if color_data.dtype == 'object' or color_data.dtype.name == 'category':
            auto_type = 'categorical'
        else:
            auto_type = 'continuous'

    # Check for special columns
    elif color == 'potential' and 'potential' in adata.obs:
        color_data = adata.obs['potential'].values
        auto_type = 'continuous'
    elif color == 'stationary' and 'stationary' in adata.obs:
        color_data = adata.obs['stationary'].values
        auto_type = 'continuous'

    else:
        available_obs = list(adata.obs.columns)
        available_genes = list(adata.var_names[:10])  # Show first 10 genes
        raise ValueError(f"Color variable '{color}' not found. "
                        f"Available obs columns: {available_obs[:10]}... "
                        f"Available genes: {available_genes}...")

    # Determine final color type
    if color_type == 'auto':
        final_color_type = auto_type
    elif color_type == 'categorical':
        # Force categorical: convert if needed
        if auto_type == 'continuous':
            # Bin continuous values into categories
            if hasattr(color_data, 'values'):
                color_data = color_data.values
            # Use quantile-based bins
            try:
                binned = pd.qcut(color_data, q=5, duplicates='drop')
                color_data = binned.astype(str)
            except:
                # Fallback to simple binning
                percentiles = np.percentile(color_data, [0, 20, 40, 60, 80, 100])
                color_data = pd.cut(color_data, bins=np.unique(percentiles), include_lowest=True).astype(str)
        final_color_type = 'categorical'
    elif color_type == 'continuous':
        # Force continuous: convert categorical if needed
        if auto_type == 'categorical':
            # Try to convert to numeric
            try:
                color_data = pd.to_numeric(color_data, errors='coerce')
                # Fill NaN with mode
                if np.any(np.isnan(color_data)):
                    mode_val = color_data[~np.isnan(color_data)].mode()
                    if len(mode_val) > 0:
                        color_data = color_data.fillna(mode_val.iloc[0])
                    else:
                        color_data = color_data.fillna(0)
            except:
                # Use category codes
                color_data = color_data.astype('category').cat.codes.values
        final_color_type = 'continuous'
    else:
        final_color_type = auto_type

    # Convert to values if needed
    if hasattr(color_data, 'values'):
        color_values = color_data.values
    else:
        color_values = color_data

    return color_values, final_color_type


def _get_colormap_colors(colormap_name: str, n_colors: int):
    """
    Get a list of colors from a colormap name.

    Parameters
    ----------
    colormap_name : str
        Name of matplotlib colormap or seaborn palette
    n_colors : int
        Number of colors needed

    Returns
    -------
    colors : list
        List of RGB color tuples
    """
    # Try matplotlib colormap first
    try:
        cmap = plt.get_cmap(colormap_name)
        if hasattr(cmap, 'N'):
            # Quantitative colormap (like tab20, Set1, etc.)
            if cmap.N <= 256:
                # Use discrete colors for qualitative colormaps
                indices = np.linspace(0, 1, n_colors)
                colors = [cmap(i) for i in indices]
            else:
                colors = [cmap(i / n_colors) for i in range(n_colors)]
        else:
            colors = [cmap(i / n_colors) for i in range(n_colors)]
        return [c[:3] for c in colors]  # Remove alpha channel
    except ValueError:
        pass

    # Try seaborn palette
    try:
        colors = sns.color_palette(colormap_name, n_colors)
        return colors
    except:
        pass

    # Fallback to husl
    print(f"Warning: Colormap '{colormap_name}' not found, using 'husl'")
    return sns.color_palette('husl', n_colors)


def _create_embedding_plot(embedding, color_values, color_type, color_name,
                          figsize, point_size, alpha, colormap, title,
                          max_categories=20, legend_loc='best'):
    """Create the embedding visualization plot."""

    # Set up plotting style
    plt.style.use('default')

    fig, ax = plt.subplots(figsize=figsize)

    if color_type == 'categorical':
        # Categorical coloring - use single scatter call for better rasterization
        unique_categories = pd.Series(color_values).unique()
        n_categories = len(unique_categories)

        # Check if too many categories
        if n_categories > max_categories:
            print(f"Warning: {n_categories} categories exceeds max_categories ({max_categories})")
            print(f"Showing top {max_categories} categories by frequency")
            # Get top categories by frequency
            color_series = pd.Series(color_values)
            top_cats = color_series.value_counts().head(max_categories).index
            mask = color_series.isin(top_cats).values
            color_values_filtered = color_series[mask].values
            embedding_filtered = embedding[mask]
            unique_categories = top_cats.tolist()
            n_categories = max_categories
        else:
            color_values_filtered = color_values
            embedding_filtered = embedding

        # Get colors from colormap
        palette = _get_colormap_colors(colormap, n_categories)

        # Create color mapping for all points
        color_map = {str(cat): palette[i] for i, cat in enumerate(unique_categories)}
        colors_array = np.array([color_map[str(cat)] for cat in color_values_filtered])

        # Single scatter call for entire dataset (better for rasterization)
        scatter = ax.scatter(embedding_filtered[:, 0], embedding_filtered[:, 1],
                           c=colors_array,
                           s=point_size,
                           alpha=alpha,
                           edgecolors='none',
                           rasterized=True)

        # Add legend using dummy scatter plots
        legend_elements = []
        for i, category in enumerate(unique_categories):
            legend_elements.append(plt.Line2D([0], [0], marker='o', color='w',
                                              markerfacecolor=palette[i], markersize=8,
                                              label=str(category)))

        legend = ax.legend(handles=legend_elements, loc=legend_loc,
                          bbox_to_anchor=(1.05, 1) if legend_loc == 'best' else None,
                          framealpha=0.9, fontsize=8)

    else:
        # Continuous coloring
        scatter = ax.scatter(embedding[:, 0], embedding[:, 1],
                           c=color_values,
                           cmap=colormap,
                           s=point_size,
                           alpha=alpha,
                           edgecolors='none',
                           rasterized=True)

        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(color_name)

    # Set labels and title
    ax.set_xlabel('Dimension 1')
    ax.set_ylabel('Dimension 2')

    if title:
        ax.set_title(title)
    else:
        ax.set_title(f'Potentia Embedding Colored by {color_name}')

    # Enable axis ticks with coordinate values
    ax.tick_params(axis='both', which='major', labelsize=8)

    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')

    # Set equal aspect ratio
    ax.set_aspect('equal')

    # Optimize layout
    if color_type == 'categorical':
        fig.subplots_adjust(left=0.1, bottom=0.1, right=0.85, top=0.9)
    else:
        fig.subplots_adjust(left=0.1, bottom=0.1, right=0.88, top=0.9)

    return fig
