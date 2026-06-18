"""
Core plotting functions for plot_dynamics plugin.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
import matplotlib as mpl
from scipy.interpolate import griddata
import pandas as pd
import warnings

# Optional: use seaborn for better default styles
try:
    import seaborn as sns
    sns.set_style('white')
    sns.set_context('paper')
except ImportError:
    pass


def plot_dynamics(ax, Y, V, U, color_values, color_is_categorical, elements, bounds, args):
    """
    Orchestrate the drawing of selected elements in the correct order.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to draw on.
    Y : ndarray of shape (n_cells, 2)
        Embedding coordinates.
    V : ndarray of shape (n_cells, 2) or None
        Vector field in embedding space.
    U : ndarray of shape (n_cells,) or None
        Potential values.
    color_values : ndarray or Series or None
        Values used to color scatter points.
    color_is_categorical : bool
        Whether color_values are categorical.
    elements : list of str
        List of elements to draw.
    bounds : tuple (xmin, xmax, ymin, ymax)
        Data bounds for grid generation.
    args : argparse.Namespace
        Parsed arguments containing all plotting parameters.

    Returns
    -------
    cbar_mappable : ScalarMappable or None
        Mappable for colorbar (if continuous coloring was used).
    legend_handles : list or None
        Handles for legend (if categorical coloring was used).
    """
    x_min, x_max, y_min, y_max = bounds
    # Add small margins (5%)
    margin_x = (x_max - x_min) * 0.05
    margin_y = (y_max - y_min) * 0.05
    plot_bounds = (x_min - margin_x, x_max + margin_x,
                   y_min - margin_y, y_max + margin_y)

    # Precompute grids for interpolation if needed
    grid_data = {}  # cache grids for each resolution

    # We'll collect colorbar mappable and legend handles
    cbar_mappable = None
    legend_handles = None

    # Draw elements in order: heatmap, contours, scatter, stream, arrows
    # (scatter is placed before stream/arrows so it serves as background)

    # --- Heatmap ---
    if 'heatmap' in elements:
        if U is None and args.heatmap_field == 'potential':
            raise ValueError("Potential data required for heatmap (--heatmap-field potential)")
        if args.heatmap_field == 'vector_magnitude' and V is None:
            raise ValueError("Vector field required for heatmap of vector magnitude")
        # Determine field to plot
        if args.heatmap_field == 'potential':
            field = U
        else:  # vector_magnitude
            field = np.linalg.norm(V, axis=1)
        # Interpolate to grid
        grid_res = args.heatmap_grid_res
        if grid_res not in grid_data:
            grid_data[grid_res] = _make_grid(plot_bounds, grid_res)
        XI, YI = grid_data[grid_res]
        ZI = griddata(Y, field, (XI, YI), method='cubic', fill_value=np.nan)
        # Mask NaNs (regions without data)
        ZI = np.ma.masked_invalid(ZI)
        # Plot
        im = ax.pcolormesh(XI, YI, ZI, shading='auto',
                           cmap=args.heatmap_colormap,
                           alpha=args.heatmap_alpha,
                           rasterized=True)
        cbar_mappable = im

    # --- Contours ---
    if 'contours' in elements:
        if U is None:
            raise ValueError("Potential data required for contours")
        grid_res = args.contour_grid_res
        if grid_res not in grid_data:
            grid_data[grid_res] = _make_grid(plot_bounds, grid_res)
        XI, YI = grid_data[grid_res]
        ZI = griddata(Y, U, (XI, YI), method='cubic', fill_value=np.nan)
        ZI = np.ma.masked_invalid(ZI)
        if args.contour_fill:
            cont = ax.contourf(XI, YI, ZI, levels=args.contour_levels,
                               cmap=args.contour_colormap,
                               alpha=args.contour_alpha,
                               linewidths=args.contour_linewidths)
        else:
            cont = ax.contour(XI, YI, ZI, levels=args.contour_levels,
                              cmap=args.contour_colormap,
                              alpha=args.contour_alpha,
                              linewidths=args.contour_linewidths)
        cbar_mappable = cont

    # --- Scatter ---
    if 'scatter' in elements:
        if color_values is None:
            # Uniform color (gray)
            sc = ax.scatter(Y[:,0], Y[:,1],
                            s=args.scatter_size,
                            c='gray',
                            alpha=args.scatter_alpha,
                            edgecolor=args.scatter_edgecolor,
                            rasterized=args.scatter_rasterized)
        elif color_is_categorical:
            # Convert categorical to codes, build colormap
            codes, uniques = pd.factorize(color_values)
            n_cats = len(uniques)
            # Get colormap from palette name
            cmap = plt.get_cmap(args.scatter_categorical_palette, n_cats)
            colors = cmap(codes)
            sc = ax.scatter(Y[:,0], Y[:,1],
                            s=args.scatter_size,
                            c=colors,
                            alpha=args.scatter_alpha,
                            edgecolor=args.scatter_edgecolor,
                            rasterized=args.scatter_rasterized)
            # Create legend handles
            legend_handles = [Patch(color=cmap(i), label=uniques[i]) for i in range(n_cats)]
        else:
            # Continuous
            sc = ax.scatter(Y[:,0], Y[:,1],
                            s=args.scatter_size,
                            c=color_values,
                            cmap=args.scatter_colormap,
                            alpha=args.scatter_alpha,
                            edgecolor=args.scatter_edgecolor,
                            rasterized=args.scatter_rasterized)
            cbar_mappable = sc

    # --- Streamlines ---
    if 'stream' in elements:
        if V is None:
            raise ValueError("Vector field required for streamlines")
        grid_res = args.stream_grid_res
        if grid_res not in grid_data:
            grid_data[grid_res] = _make_grid(plot_bounds, grid_res)
        XI, YI = grid_data[grid_res]
        # Interpolate vector components
        Vx = V[:,0]
        Vy = V[:,1]
        Vxi = griddata(Y, Vx, (XI, YI), method='cubic', fill_value=0)
        Vyi = griddata(Y, Vy, (XI, YI), method='cubic', fill_value=0)
        # Compute magnitude for coloring if needed
        if args.stream_color == 'magnitude':
            mag = np.sqrt(Vxi**2 + Vyi**2)
            stream = ax.streamplot(XI, YI, Vxi, Vyi,
                                   color=mag,
                                   cmap='viridis',
                                   density=args.stream_density,
                                   linewidth=args.stream_linewidth,
                                   arrowsize=args.stream_arrowsize,
                                   arrowstyle='->')
            # Create a mappable for colorbar
            norm = Normalize(vmin=mag.min(), vmax=mag.max())
            sm = ScalarMappable(norm=norm, cmap='viridis')
            sm.set_array([])
            cbar_mappable = sm
        else:
            # Uniform color
            stream = ax.streamplot(XI, YI, Vxi, Vyi,
                                   color=args.stream_color,
                                   density=args.stream_density,
                                   linewidth=args.stream_linewidth,
                                   arrowsize=args.stream_arrowsize,
                                   arrowstyle='->')

    # --- Arrows ---
    if 'arrows' in elements:
        if V is None:
            raise ValueError("Vector field required for arrows")
        # Subsample arrows
        if args.arrow_subsample and args.arrow_subsample < Y.shape[0]:
            rng = np.random.default_rng(42)
            idx = rng.choice(Y.shape[0], args.arrow_subsample, replace=False)
            Y_arrow = Y[idx]
            V_arrow = V[idx]
        else:
            Y_arrow = Y
            V_arrow = V

        # Determine scale
        if args.arrow_auto_scale and args.arrow_scale is None:
            # Compute automatic scale
            scale = _auto_arrow_scale(Y_arrow, V_arrow, plot_bounds, args.arrow_max_length_ratio)
        else:
            scale = args.arrow_scale if args.arrow_scale is not None else 30

        # Determine color
        if args.arrow_color == 'magnitude':
            mag = np.linalg.norm(V_arrow, axis=1)
            q = ax.quiver(Y_arrow[:,0], Y_arrow[:,1],
                          V_arrow[:,0], V_arrow[:,1],
                          mag,
                          cmap='viridis',
                          scale=scale,
                          width=args.arrow_width,
                          alpha=args.arrow_alpha)
            cbar_mappable = q
        else:
            q = ax.quiver(Y_arrow[:,0], Y_arrow[:,1],
                          V_arrow[:,0], V_arrow[:,1],
                          color=args.arrow_color,
                          scale=scale,
                          width=args.arrow_width,
                          alpha=args.arrow_alpha)

    # Return the last mappable and legend handles for figure-level colorbar/legend
    return cbar_mappable, legend_handles


def _make_grid(bounds, res):
    """
    Create a 2D meshgrid within bounds.
    """
    x_min, x_max, y_min, y_max = bounds
    xi = np.linspace(x_min, x_max, res)
    yi = np.linspace(y_min, y_max, res)
    return np.meshgrid(xi, yi)


def _auto_arrow_scale(Y, V, bounds, max_ratio=0.05):
    """
    Automatically determine quiver scale so that the longest arrow
    does not exceed a fraction of the plot's smallest span.

    Parameters
    ----------
    Y : ndarray (n,2)
        Arrow starting points.
    V : ndarray (n,2)
        Vector field.
    bounds : tuple (xmin, xmax, ymin, ymax)
        Plot bounds (including margins).
    max_ratio : float
        Maximum arrow length as fraction of min plot span.

    Returns
    -------
    scale : float
        Recommended scale for quiver.
    """
    # Compute vector magnitudes
    magnitudes = np.linalg.norm(V, axis=1)
    max_mag = magnitudes.max() if magnitudes.size > 0 else 1.0

    # Compute plot span in x and y
    x_span = bounds[1] - bounds[0]
    y_span = bounds[3] - bounds[2]
    min_span = min(x_span, y_span)

    # Desired maximum arrow length
    target_max_length = min_span * max_ratio

    # quiver scale = vector length / arrow length, so scale = max_mag / target_max_length
    scale = max_mag / target_max_length if target_max_length > 0 else 1.0
    return scale
