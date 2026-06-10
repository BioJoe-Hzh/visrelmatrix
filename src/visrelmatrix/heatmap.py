"""
Heatmap visualization module for relationship matrices.

Provides hierarchical clustering heatmaps with population coloring
and cluster extraction capabilities.

Layout design based on kinship_heatmap.py with optimized spacing
for dendrograms, colorbar, and population legend.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union, Any, TYPE_CHECKING
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib import cm as mpl_cm
from matplotlib import colors as mpl_colors
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.cluster.hierarchy import optimal_leaf_ordering
from scipy.spatial.distance import squareform
from textwrap import dedent

if TYPE_CHECKING:
    import plotly.graph_objects as go

from .matrix import RelationshipMatrix
from .colors import generate_population_colors, get_colormap

logger = logging.getLogger(__name__)


def perform_hierarchical_clustering(
    matrix: np.ndarray,
    method: str = 'ward',
    optimal_ordering: bool = True,
) -> np.ndarray:
    """
    Perform hierarchical clustering on a relationship matrix.
    
    Parameters
    ----------
    matrix : np.ndarray
        Square relationship/distance matrix.
    method : str, default 'ward'
        Linkage method: 'ward', 'complete', 'average', 'single'.
    optimal_ordering : bool, default True
        Whether to apply optimal leaf ordering.
    
    Returns
    -------
    np.ndarray
        Linkage matrix for scipy hierarchical clustering.
    """
    logger.info(f"Performing hierarchical clustering (method: {method})")
    
    # Convert relationship to distance (1 - value for similarity-based)
    distance_matrix = 1 - matrix
    
    # Ensure positive and symmetric
    distance_matrix = np.maximum(distance_matrix, 0)
    distance_matrix = (distance_matrix + distance_matrix.T) / 2
    np.fill_diagonal(distance_matrix, 0)
    
    # Convert to condensed form
    condensed = squareform(distance_matrix, checks=False)
    
    # Perform clustering
    linkage_matrix = linkage(condensed, method=method)
    
    # Apply optimal leaf ordering
    if optimal_ordering:
        try:
            linkage_matrix = optimal_leaf_ordering(linkage_matrix, condensed)
            logger.info("Applied optimal leaf ordering")
        except Exception as e:
            logger.warning(f"Optimal leaf ordering failed: {e}")
    
    logger.info("Hierarchical clustering completed")
    return linkage_matrix


def get_cluster_assignments(
    linkage_matrix: np.ndarray,
    n_clusters: Optional[int] = None,
    distance_threshold: Optional[float] = None,
    sample_ids: Optional[List[str]] = None,
) -> Dict[int, List[str]]:
    """
    Get cluster assignments from hierarchical clustering.
    
    Parameters
    ----------
    linkage_matrix : np.ndarray
        Linkage matrix from hierarchical clustering.
    n_clusters : int, optional
        Number of clusters to extract.
    distance_threshold : float, optional
        Distance threshold for cutting the dendrogram.
        If both n_clusters and distance_threshold are provided,
        n_clusters takes precedence.
    sample_ids : List[str], optional
        Sample IDs to use in output. If None, uses integer indices.
    
    Returns
    -------
    Dict[int, List[str]]
        Dictionary mapping cluster ID to list of samples.
    
    Examples
    --------
    >>> clusters = get_cluster_assignments(linkage_matrix, n_clusters=5)
    >>> for cluster_id, samples in clusters.items():
    ...     print(f"Cluster {cluster_id}: {len(samples)} samples")
    """
    if n_clusters is not None:
        cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
    elif distance_threshold is not None:
        cluster_labels = fcluster(linkage_matrix, distance_threshold, criterion='distance')
    else:
        raise ValueError("Either n_clusters or distance_threshold must be provided")
    
    # Group samples by cluster
    clusters = {}
    for i, label in enumerate(cluster_labels):
        if label not in clusters:
            clusters[label] = []
        
        if sample_ids is not None:
            clusters[label].append(sample_ids[i])
        else:
            clusters[label].append(i)
    
    # Sort clusters by size
    clusters = dict(sorted(clusters.items(), key=lambda x: len(x[1]), reverse=True))
    
    logger.info(f"Extracted {len(clusters)} clusters")
    for cid, samples in clusters.items():
        logger.debug(f"  Cluster {cid}: {len(samples)} samples")
    
    return clusters


def _calculate_dynamic_font_sizes(optimal_size: float) -> Tuple[int, int, int]:
    """
    Calculate dynamic font sizes based on figure size.
    
    Returns (title_fontsize, label_fontsize, tick_fontsize).
    """
    # Base sizes
    base_title_size = 20
    base_label_size = 14
    base_tick_size = 10
    
    # Scale factor based on optimal size (8-20 inches range)
    size_factor = (optimal_size - 8) / (20 - 8)
    size_factor = max(0, min(1, size_factor))  # Clamp to [0, 1]
    
    # Dynamic font sizes
    title_fontsize = int(base_title_size + size_factor * 22)  # 20-42 range
    label_fontsize = int(base_label_size + size_factor * 14)  # 14-28 range
    tick_fontsize = int(base_tick_size + size_factor * 10)    # 10-20 range
    
    return title_fontsize, label_fontsize, tick_fontsize


def plot_heatmap(
    rm: RelationshipMatrix,
    output: Optional[Union[str, Path]] = None,
    cluster: bool = True,
    cluster_method: str = 'ward',
    n_clusters: Optional[int] = None,
    cmap: Optional[str] = None,
    color_mode: str = 'auto',
    positive_only: bool = False,
    show_labels: bool = False,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    dpi: int = 600,
) -> Tuple[plt.Figure, Optional[np.ndarray], Optional[Dict[int, List[str]]]]:
    """
    Create a heatmap visualization of a relationship matrix.
    
    Uses optimized layout with proper spacing for dendrograms,
    colorbar, and population legend.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix to visualize.
    output : str or Path, optional
        Output file path (PNG, PDF, SVG supported).
    cluster : bool, default True
        Whether to apply hierarchical clustering.
    cluster_method : str, default 'ward'
        Clustering method: 'ward', 'complete', 'average', 'single'.
    n_clusters : int, optional
        If provided, extract and return cluster assignments.
    cmap : str, optional
        Matplotlib colormap. If None, auto-selects based on data.
    color_mode : str, default 'auto'
        Color mapping mode:
        - 'auto': Auto-select based on data range
        - 'full_range': Use actual min/max values
        - 'positive_only': Clip negatives to 0
        - 'normalise_minor': Normalize negatives to [-0.5, 0]
    positive_only : bool, default False
        Legacy option. If True, equivalent to color_mode='positive_only'.
    show_labels : bool, default False
        Whether to show sample labels on axes.
    figsize : Tuple[float, float], optional
        Figure size in inches. If None, auto-calculated.
    title : str, optional
        Plot title. If None, auto-generated.
    dpi : int, default 600
        Output resolution.
    
    Returns
    -------
    Tuple[plt.Figure, np.ndarray, Dict]
        - Matplotlib Figure object
        - Linkage matrix (None if cluster=False)
        - Cluster assignments (None if n_clusters not provided)
    """
    # Get matrix data
    matrix = rm.matrix.copy()
    sample_ids = rm.sample_ids
    n_samples = rm.n_samples
    
    # Check actual data range
    actual_min = np.nanmin(matrix)
    actual_max = np.nanmax(matrix)
    logger.info(f"Actual data range: {actual_min:.4f} to {actual_max:.4f}")
    
    # Keep original matrix for clustering (important: clustering should use full data)
    matrix_for_clustering = matrix.copy()
    
    # Matrix for display (may be modified by color_mode)
    display_matrix = matrix.copy()
    
    # Handle positive_only legacy option
    if positive_only:
        color_mode = 'positive_only'
    
    # Apply color mode logic (affects display_matrix only)
    if color_mode == 'auto':
        if actual_min < 0:
            # Data contains negative values - use symmetric red-blue
            final_cmap = 'RdBu_r' if cmap is None else cmap
            max_abs_value = max(abs(actual_min), abs(actual_max))
            vmin = -max_abs_value
            vmax = max_abs_value
            center = 0.0
            logger.info(f"Auto-selected RdBu_r colormap (symmetric range)")
        else:
            # Positive only - use yellow-red
            final_cmap = 'YlOrRd' if cmap is None else cmap
            vmin = 0.0
            vmax = actual_max
            center = None
            logger.info(f"Auto-selected YlOrRd colormap (positive range)")
    
    elif color_mode == 'full_range':
        final_cmap = cmap or 'YlOrRd'
        vmin = actual_min
        vmax = actual_max
        center = None
    
    elif color_mode == 'positive_only':
        final_cmap = cmap or 'YlOrRd'
        vmin = 0.0
        vmax = max(actual_max, 0.5)  # Ensure reasonable max for KING data
        center = None
        display_matrix = np.maximum(display_matrix, 0)
        logger.info("Display: clipped negative values to 0 (clustering uses original data)")
    
    elif color_mode == 'normalise_minor':
        final_cmap = cmap or 'RdBu_r'
        negative_mask = display_matrix < 0
        if negative_mask.any():
            min_negative = display_matrix[negative_mask].min()
            display_matrix[negative_mask] = (display_matrix[negative_mask] / min_negative) * (-0.5)
            logger.info(f"Normalized negative values from {min_negative:.4f} to -0.5")
        vmin = -0.5
        vmax = actual_max
        center = 0.0
    
    else:
        raise ValueError(f"Unknown color_mode: {color_mode}")
    
    logger.info(f"Using colormap: {final_cmap}")
    
    # Set up plot style
    plt.style.use('default')
    sns.set_theme(style="white")
    
    # Calculate optimal figure size to ensure square cells
    min_cell_size = 0.03
    optimal_size = max(8, n_samples * min_cell_size)
    optimal_size = min(optimal_size, 20)  # Max 20 inches
    
    # Calculate dynamic font sizes
    title_fontsize, label_fontsize, tick_fontsize = _calculate_dynamic_font_sizes(optimal_size)
    logger.debug(f"Font sizes - Title: {title_fontsize}, Label: {label_fontsize}, Tick: {tick_fontsize}")
    
    # Override figsize if not provided
    if figsize is None:
        figsize = (optimal_size + 6, optimal_size + 4)
    
    # Perform clustering on ORIGINAL matrix (including negative values for proper distance)
    linkage_matrix = None
    cluster_assignments = None
    
    if cluster:
        linkage_matrix = perform_hierarchical_clustering(
            matrix_for_clustering, method=cluster_method
        )
        
        if n_clusters is not None:
            cluster_assignments = get_cluster_assignments(
                linkage_matrix, n_clusters=n_clusters, sample_ids=sample_ids
            )
    
    # Create population colors if available
    row_colors = None
    col_colors = None
    pop_colors = None
    populations = None
    
    if rm.has_population:
        populations = rm.populations
        pop_colors = generate_population_colors(populations)
        sample_colors = []
        
        for sample in sample_ids:
            pop = rm.get_population(sample)
            if pop and pop in pop_colors:
                sample_colors.append(pop_colors[pop])
            else:
                sample_colors.append('#808080')
        
        row_colors = sample_colors
        col_colors = sample_colors
    
    # Create heatmap
    logger.info("Creating heatmap...")
    
    if cluster and linkage_matrix is not None:
        # Create clustered heatmap with seaborn clustermap
        # Use display_matrix for visualization, linkage_matrix from original data
        g = sns.clustermap(
            pd.DataFrame(display_matrix, index=sample_ids, columns=sample_ids),
            row_linkage=linkage_matrix,
            col_linkage=linkage_matrix,
            cmap=final_cmap,
            center=center,
            vmin=vmin,
            vmax=vmax,
            linewidths=0,
            square=True,
            xticklabels=show_labels,
            yticklabels=show_labels,
            figsize=figsize,
            cbar_pos=None,  # Disable default colorbar, we'll add custom one
            dendrogram_ratio=(0.15, 0.15),
            colors_ratio=0.03 if row_colors else 0.01,
            tree_kws={'linewidths': 1.5},
            row_colors=row_colors,
            col_colors=col_colors,
            row_cluster=True,
            col_cluster=True,
            mask=None,
            annot=False,
            rasterized=False,
        )
        
        fig = g.fig
        
        # Customize axes
        g.ax_heatmap.set_xlabel('')
        g.ax_heatmap.set_ylabel('')
        g.ax_heatmap.tick_params(left=False, bottom=False)
        
        # Add title with proper spacing (skip if explicitly empty string)
        if title is None:
            method_str = f"Hierarchical Clustering ({cluster_method.capitalize()})"
            title = f"Relationship Matrix Heatmap (n={n_samples}, {method_str})"
        if title != "":
            fig.suptitle(title, fontsize=title_fontsize, fontweight='bold', y=0.95)
        
        # Adjust subplot layout to prevent overlaps
        plt.subplots_adjust(top=0.90, right=0.82, left=0.15, bottom=0.15)
        
        # Create perfectly aligned legend elements
        legend_base_x = 0.855
        
        # Add custom colorbar
        cbar_x = legend_base_x
        cbar_y = 0.55
        cbar_width = 0.015
        cbar_height = 0.2
        
        cbar_ax = fig.add_axes([cbar_x, cbar_y, cbar_width, cbar_height])
        im = g.ax_heatmap.collections[0]
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.ax.tick_params(labelsize=tick_fontsize)
        
        # Add population legend if available
        if row_colors and pop_colors and populations:
            _add_population_legend_aligned(
                fig, populations, pop_colors,
                legend_base_x, cbar_y,
                label_fontsize, tick_fontsize
            )
            logger.info("Added aligned colorbar and population legend")
        else:
            logger.info("Added colorbar only")
        
    else:
        # Simple heatmap without clustering
        fig, ax = plt.subplots(figsize=(optimal_size + 2, optimal_size + 1))
        
        im = sns.heatmap(
            pd.DataFrame(display_matrix, index=sample_ids, columns=sample_ids),
            cmap=final_cmap,
            center=center,
            vmin=vmin,
            vmax=vmax,
            ax=ax,
            cbar_kws={'shrink': 0.8, 'aspect': 20, 'pad': 0.02, 'label': 'Coefficient'},
            linewidths=0,
            square=True,
            xticklabels=show_labels,
            yticklabels=show_labels,
            mask=None,
            annot=False,
            rasterized=False,
        )
        
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(left=False, bottom=False)
        
        if title is None:
            title = f"Relationship Matrix Heatmap (n={n_samples}, No Clustering)"
        
        if title != "":
            fig.suptitle(title, fontsize=title_fontsize, fontweight='bold')
        
        # Set colorbar font sizes
        cbar = ax.collections[0].colorbar
        cbar.ax.yaxis.label.set_size(label_fontsize)
        cbar.ax.tick_params(labelsize=tick_fontsize)
        
        # Add population legend if available
        if pop_colors and populations:
            _add_population_legend_simple(fig, populations, pop_colors, tick_fontsize)
        
        plt.tight_layout()
    
    # Save if output path provided
    if output:
        output = Path(output)
        logger.info(f"Saving heatmap to: {output}")
        fig.savefig(output, dpi=dpi, bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.close(fig)
    else:
        plt.show()
    
    return fig, linkage_matrix, cluster_assignments


def _parse_plotly_colorscale(colorscale: Optional[str], fallback: str = 'RdBu'):
    """Parse colorscale string or comma-separated list for Plotly."""
    if not colorscale:
        return fallback
    
    if ',' in colorscale:
        parsed = [c.strip() for c in colorscale.split(',') if c.strip()]
        return parsed if parsed else fallback
    
    return colorscale


def _mpl_cmap_to_plotly(cmap_name: str, n: int = 256):
    """Convert a Matplotlib cmap name to Plotly colorscale list."""
    try:
        cmap = mpl_cm.get_cmap(cmap_name, n)
    except Exception:
        cmap = mpl_cm.get_cmap('RdBu', n)
    scale = []
    for i in range(n):
        color = mpl_colors.to_hex(cmap(i))
        scale.append((i / (n - 1), color))
    return scale


def _plotly_dendrogram_from_linkage(
    linkage_matrix: np.ndarray,
    labels: List[str],
) -> Tuple[List["go.Scatter"], List[str], float]:
    """
    Build Plotly dendrogram traces from a SciPy linkage matrix.
    
    Returns traces, leaf order (labels), and maximum height.
    Branches are rendered in a single neutral color (no cluster colors).
    """
    # Local import to avoid hard dependency when Plotly is unused
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("plotly is required for --plotly. Install with: pip install plotly")
    
    # Compute dendrogram without plotting to get coordinates
    dendro = dendrogram(linkage_matrix, labels=labels, no_plot=True)
    
    icoord = dendro['icoord']
    dcoord = dendro['dcoord']
    ordered_labels = dendro['ivl']
    
    # SciPy uses x=5,15,... spacing; rescale to leaf indices so it aligns with heatmap order
    def rescale(xs):
        return [(x - 5.0) / 10.0 for x in xs]
    
    traces = []
    max_height = 0.0
    for xs, ys in zip(icoord, dcoord):
        max_height = max(max_height, max(ys))
        traces.append(
            go.Scatter(
                x=rescale(xs),
                y=ys,
                mode='lines',
                line=dict(color='#555555', width=1.5),
                hoverinfo='skip',
                showlegend=False,
            )
        )
    
    return traces, ordered_labels, max_height


def plot_heatmap_plotly(
    rm: RelationshipMatrix,
    output: Optional[Union[str, Path]] = None,
    colorscale: Optional[str] = None,
    cmap: Optional[str] = None,
    color_mode: str = 'auto',
    positive_only: bool = False,
    title: Optional[str] = None,
    show_labels: bool = False,
    cluster: bool = True,
    cluster_method: str = 'ward',
) -> Any:
    """
    Create an interactive Plotly heatmap with selection support.
    
    Notes
    -----
    - Saves HTML when output is provided (recommended).
    - Hover shows sample IDs, populations, and value.
    - Box/lasso select or click will list selected cells in a side panel.
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError("plotly is required for --plotly. Install with: pip install plotly")
    
    matrix = rm.matrix
    # Keep original data for clustering (consistent with matplotlib heatmap)
    matrix_for_clustering = matrix.copy()
    display_matrix = matrix.copy()
    
    if positive_only:
        color_mode = 'positive_only'
    
    sample_ids = rm.sample_ids
    n_samples = rm.n_samples
    
    logger.info(f"Creating Plotly heatmap for {n_samples} samples")
    
    pop_colors = generate_population_colors(rm.populations) if rm.has_population else None
    sample_to_pop = rm.sample_to_pop or {}
    
    # Match color-mode logic to matplotlib heatmap
    actual_min = np.nanmin(matrix)
    actual_max = np.nanmax(matrix)
    if color_mode == 'auto':
        if actual_min < 0:
            default_cmap_name = cmap or 'RdBu_r'
            max_abs_value = max(abs(actual_min), abs(actual_max))
            zmin = -max_abs_value
            zmax = max_abs_value
        else:
            default_cmap_name = cmap or 'YlOrRd'
            zmin = 0.0
            zmax = actual_max
    elif color_mode == 'full_range':
        default_cmap_name = cmap or 'YlOrRd'
        zmin = actual_min
        zmax = actual_max
    elif color_mode == 'positive_only':
        default_cmap_name = cmap or 'YlOrRd'
        zmin = 0.0
        zmax = max(actual_max, 0.5)
        display_matrix = np.maximum(display_matrix, 0)
        logger.info("Plotly display: clipped negative values to 0 (clustering uses original data)")
    elif color_mode == 'normalise_minor':
        default_cmap_name = cmap or 'RdBu_r'
        negative_mask = display_matrix < 0
        if negative_mask.any():
            min_negative = display_matrix[negative_mask].min()
            display_matrix[negative_mask] = (display_matrix[negative_mask] / min_negative) * (-0.5)
            logger.info(f"Plotly display: normalized negative values from {min_negative:.4f} to -0.5")
        zmin = -0.5
        zmax = actual_max
    else:
        raise ValueError(f"Unknown color_mode: {color_mode}")
    
    # Dendrogram/tree ordering if clustering enabled
    ordered_ids = sample_ids
    linkage_matrix = None
    dendro_traces = []
    max_height = 1.0
    
    if cluster:
        # Hierarchical clustering
        linkage_matrix = perform_hierarchical_clustering(matrix_for_clustering, method=cluster_method)
        dendro_traces, ordered_ids, max_height = _plotly_dendrogram_from_linkage(
            linkage_matrix,
            labels=sample_ids,
        )
        logger.info(f"Reordered samples by hierarchical clustering (method={cluster_method})")
    
    # Reorder matrix and customdata according to ordered_ids
    id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
    ordered_indices = [id_to_idx[sid] for sid in ordered_ids]
    matrix_ordered = display_matrix[np.ix_(ordered_indices, ordered_indices)]
    positions = list(range(len(ordered_ids)))
    
    # Build customdata for hover/selection: [sample1, sample2, pop1, pop2]
    customdata = []
    for s1 in ordered_ids:
        row = []
        pop1 = sample_to_pop.get(s1, "N/A") or "N/A"
        for s2 in ordered_ids:
            pop2 = sample_to_pop.get(s2, "N/A") or "N/A"
            row.append([s1, s2, pop1, pop2])
        customdata.append(row)
    
    # Determine z range ignoring NaN if defaults were not set
    if zmin is None or zmax is None:
        finite_vals = matrix_ordered[np.isfinite(matrix_ordered)]
        zmin = float(np.min(finite_vals)) if finite_vals.size else None
        zmax = float(np.max(finite_vals)) if finite_vals.size else None
    
    # Match default cmap to Matplotlib style
    base_colorscale = _mpl_cmap_to_plotly(default_cmap_name)
    colorscale_parsed = _parse_plotly_colorscale(colorscale, fallback=base_colorscale)
    
    # Build heatmap trace
    heatmap_trace = go.Heatmap(
        z=matrix_ordered,
        x=positions,
        y=positions,
        colorscale=colorscale_parsed,
        colorbar=dict(title="Coefficient", thickness=18, len=0.8, y=0.4),
        customdata=customdata,
        hovertemplate="<b>%{customdata[0]}</b> ↔ <b>%{customdata[1]}</b><br>"
                      "Pop1: %{customdata[2]}<br>"
                      "Pop2: %{customdata[3]}<br>"
                      "Value: %{z:.4f}<extra></extra>",
        zmin=zmin,
        zmax=zmax,
    )
    
    # Create subplot layout with dendrogram (optional) + heatmap
    if cluster and linkage_matrix is not None and dendro_traces:
        # Hierarchical clustering with dendrogram
        fig = make_subplots(
            rows=2,
            cols=1,
            row_heights=[0.25, 0.75],
            shared_xaxes=True,
            vertical_spacing=0.02,
        )
        # Add neutral-color dendrogram traces
        for trace in dendro_traces:
            fig.add_trace(trace, row=1, col=1)
        
        # Tip markers colored by population
        if rm.has_population and pop_colors:
            tip_y = -0.03 * max_height if max_height > 0 else -0.1
            tip_x = positions
            tip_colors = [pop_colors.get(sample_to_pop.get(sid, ""), '#888888') for sid in ordered_ids]
            fig.add_trace(
                go.Scatter(
                    x=tip_x,
                    y=[tip_y] * len(tip_x),
                    mode='markers',
                    marker=dict(color=tip_colors, size=6, line=dict(width=0), symbol='square'),
                    hovertemplate="<b>%{text}</b><extra></extra>",
                    text=ordered_ids,
                    name='vrm_tip_colors',
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            # Extend y-range to show markers
            fig.update_yaxes(range=[tip_y - 0.05 * max_height, max_height * 1.05], row=1, col=1)
        
        fig.add_trace(heatmap_trace, row=2, col=1)
        
        fig.update_yaxes(showticklabels=False, row=1, col=1, showgrid=False, zeroline=False)
        fig.update_xaxes(showticklabels=False, row=1, col=1)
        fig.update_xaxes(
            showticklabels=show_labels,
            tickfont=dict(size=10),
            tickmode='array',
            tickvals=positions,
            ticktext=ordered_ids,
            row=2,
            col=1,
        )
        fig.update_yaxes(
            showticklabels=show_labels,
            tickfont=dict(size=10),
            tickmode='array',
            tickvals=positions,
            ticktext=ordered_ids,
            autorange='reversed',
            row=2,
            col=1,
        )
    else:
        fig = make_subplots(rows=1, cols=1)
        fig.add_trace(heatmap_trace, row=1, col=1)
        fig.update_xaxes(
            showticklabels=show_labels,
            tickfont=dict(size=10),
            tickmode='array',
            tickvals=positions,
            ticktext=ordered_ids,
        )
        fig.update_yaxes(
            showticklabels=show_labels,
            tickfont=dict(size=10),
            tickmode='array',
            tickvals=positions,
            ticktext=ordered_ids,
            autorange='reversed',
        )
    
    fig.update_layout(
        title=None if title == "" else title,
        dragmode='zoom',
        template='plotly_white',
        margin=dict(t=70, r=320, l=70, b=70),
    )
    
    config = {
        "displaylogo": False,
        "scrollZoom": True,
        "modeBarButtonsToAdd": ["select2d", "lasso2d"],
        "doubleClick": "reset",
    }
    
    if output:
        output = Path(output)
        logger.info(f"Saving Plotly heatmap to: {output}")
        fig.write_html(
            str(output),
            include_plotlyjs='cdn',
            full_html=True,
            div_id="visrel_heatmap",
            config=config,
        )
        
        # Population legend with editable colors
        pop_items = ""
        if rm.has_population and pop_colors:
            for pop in rm.populations[:30]:
                color = pop_colors.get(pop, '#888888')
                pop_items += (
                    f'<div class="pop-item" data-pop="{pop}" style="display:flex;align-items:center;gap:6px;margin:4px 0;">'
                    f'<input type="color" value="{color}" style="width:30px;height:18px;border:none;padding:0;background:transparent;cursor:pointer;">'
                    f'<span style="width:14px;height:14px;border-radius:50%;background:{color};'
                    f'border:1px solid #ccc;display:inline-block;"></span>'
                    f'<span style="font-size:11px;">{pop}</span></div>'
                )
            if len(rm.populations) > 30:
                pop_items += f'<div style="font-size:11px;color:#666;">... +{len(rm.populations)-30} more</div>'
        else:
            pop_items = '<div style="font-size:11px;color:#666;">No population data</div>'
        
        # Colorscale options
        colorscale_options = [
            default_cmap_name,
            "Viridis",
            "Cividis",
            "Plasma",
            "Inferno",
            "RdBu",
            "YlOrRd",
            "Blues",
            "Greens",
        ]
        colorscale_options = list(dict.fromkeys(colorscale_options))  # unique, preserve order
        options_html = "".join(
            f'<option value="{opt}" {"selected" if opt == default_cmap_name else ""}>{opt}</option>'
            for opt in colorscale_options
        )
        
        ordered_ids_json = pd.Series(ordered_ids).to_json(orient='values')
        sample_to_pop_json = pd.Series(sample_to_pop).to_json()
        pop_color_json = pd.Series(pop_colors or {}).to_json()
        
        panel_html = dedent(f"""
        <div id="vrm-right-panel" style="position:fixed;top:10px;right:10px;z-index:9999;
            background:white;padding:12px 12px 12px 12px;border-radius:10px;
            box-shadow:0 2px 10px rgba(0,0,0,0.2);font-family:Arial, sans-serif;
            font-size:12px;max-width:320px;max-height:92vh;overflow-y:auto;">
            <div style="font-weight:bold;margin-bottom:6px;">Selection</div>
            <div style="color:#666;margin-bottom:8px;">Use box/lasso select or click to list cells.</div>
            <div id="selection-content" style="font-size:11px;color:#444;">No cells selected.</div>
            <div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;">
                <button id="vrm-export-samples" style="padding:4px 8px;font-size:11px;">Export samples</button>
                <button id="vrm-reset-zoom" style="padding:4px 8px;font-size:11px;">Reset zoom</button>
                <button id="vrm-save-image" style="padding:4px 8px;font-size:11px;">Save image</button>
            </div>
            <div style="margin-top:12px;border-top:1px solid #eee;padding-top:10px;">
                <div style="font-weight:bold;margin-bottom:6px;">Heatmap colors</div>
                <label style="font-size:11px;">Preset:
                    <select id="vrm-cmap-select" style="margin-left:6px;font-size:11px;">
                        {options_html}
                    </select>
                </label>
                <div style="margin-top:6px;font-size:11px;">
                    Custom colors (comma-separated hex):
                </div>
                <input id="vrm-cmap-custom" type="text" placeholder="#0000ff,#ffffff,#ff0000"
                    style="width:100%;font-size:11px;margin-top:4px;padding:4px;border:1px solid #ccc;border-radius:4px;">
                <button id="vrm-cmap-apply" style="margin-top:6px;padding:4px 8px;font-size:11px;">Apply</button>
            </div>
            <div style="margin-top:12px;border-top:1px solid #eee;padding-top:10px;">
                <div style="font-weight:bold;margin-bottom:6px;">Population colors</div>
                <div id="vrm-pop-list">
                    {pop_items}
                </div>
                <div style="font-size:10px;color:#777;margin-top:4px;">Click color box to change legend color.</div>
            </div>
        </div>
            <script>
        (function() {{
            const plot = document.getElementById('visrel_heatmap');
            const content = document.getElementById('selection-content');
            const cmapSelect = document.getElementById('vrm-cmap-select');
            const cmapCustom = document.getElementById('vrm-cmap-custom');
            const cmapApply = document.getElementById('vrm-cmap-apply');
            const popList = document.getElementById('vrm-pop-list');
            const exportBtn = document.getElementById('vrm-export-samples');
            const resetBtn = document.getElementById('vrm-reset-zoom');
            const saveBtn = document.getElementById('vrm-save-image');
            const orderedIds = {ordered_ids_json};
            const sampleToPop = {sample_to_pop_json};
            let popColors = {pop_color_json};
            if (!plot || !content) return;
            const maxItems = 50;
            let lastPoints = [];
            let currentRanges = {{}};
            function render(points, mode) {{
                if (!points || !points.length) {{
                    content.innerHTML = 'No cells selected.';
                    return;
                }}
                lastPoints = points;
                const head = mode ? '<div style="font-weight:bold;margin-bottom:4px;">' + mode + '</div>' : '';
                const items = points.slice(0, maxItems).map(p => {{
                    const s1 = p.customdata[0];
                    const s2 = p.customdata[1];
                    const pop1 = p.customdata[2];
                    const pop2 = p.customdata[3];
                    const val = (typeof p.z === 'number') ? p.z.toFixed(4) : p.z;
                    return '<div style="margin:2px 0;">' +
                        '<b>' + s1 + '</b> ↔ <b>' + s2 + '</b> = ' + val +
                        '<br><span style="color:#666;">' + pop1 + ' / ' + pop2 + '</span>' +
                        '</div>';
                }}).join('');
                const more = points.length > maxItems
                    ? '<div style="color:#888;margin-top:4px;">... +' + (points.length - maxItems) + ' more</div>'
                    : '';
                content.innerHTML = head + items + more;
            }}
            plot.on('plotly_click', ev => {{
                if (ev && ev.points) render(ev.points, 'Clicked cell');
            }});
            plot.on('plotly_selected', ev => {{
                if (ev && ev.points) render(ev.points, 'Selected cells');
                else content.innerHTML = 'No cells selected.';
            }});
            
            plot.on('plotly_relayout', ev => {{
                // Track zoom ranges for heatmap axes
                if (!ev) return;
                if (ev['xaxis.range[0]'] !== undefined) {{
                    currentRanges.x0 = ev['xaxis.range[0]'];
                    currentRanges.x1 = ev['xaxis.range[1]'];
                }}
                if (ev['xaxis2.range[0]'] !== undefined) {{
                    currentRanges.x0 = ev['xaxis2.range[0]'];
                    currentRanges.x1 = ev['xaxis2.range[1]'];
                }}
                if (ev['yaxis.range[0]'] !== undefined) {{
                    currentRanges.y0 = ev['yaxis.range[0]'];
                    currentRanges.y1 = ev['yaxis.range[1]'];
                }}
                if (ev['yaxis2.range[0]'] !== undefined) {{
                    currentRanges.y0 = ev['yaxis2.range[0]'];
                    currentRanges.y1 = ev['yaxis2.range[1]'];
                }}
            }});
            
            exportBtn?.addEventListener('click', () => {{
                const samples = new Map();
                if (lastPoints.length) {{
                    lastPoints.forEach(p => {{
                        samples.set(p.customdata[0], p.customdata[2]);
                        samples.set(p.customdata[1], p.customdata[3]);
                    }});
                }} else if (orderedIds && orderedIds.length) {{
                    // If no selection, export samples in current zoom window
                    const n = orderedIds.length;
                    const x0 = currentRanges.x0 ?? 0;
                    const x1 = currentRanges.x1 ?? (n - 1);
                    const y0 = currentRanges.y0 ?? 0;
                    const y1 = currentRanges.y1 ?? (n - 1);
                    const lo = Math.max(0, Math.floor(Math.min(x0, x1, y0, y1)));
                    const hi = Math.min(n - 1, Math.ceil(Math.max(x0, x1, y0, y1)));
                    for (let i = lo; i <= hi; i++) {{
                        const s = orderedIds[i];
                        const pop = sampleToPop[s] || 'N/A';
                        samples.set(s, pop);
                    }}
                }}
                if (!samples.size) {{
                    alert('No samples to export.');
                    return;
                }}
                const text = Array.from(samples.entries())
                    .sort((a, b) => a[0].localeCompare(b[0]))
                    .map(([s, pop]) => s + '\\t' + pop)
                    .join('\\n');
                const blob = new Blob([text], {{type: 'text/plain'}});
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'selected_samples.txt';
                a.click();
                URL.revokeObjectURL(url);
            }});
            
            resetBtn?.addEventListener('click', () => {{
                Plotly.relayout(plot, {{
                    'xaxis.autorange': true,
                    'xaxis2.autorange': true,
                    'yaxis.autorange': true,
                    'yaxis2.autorange': true
                }});
            }});
            
            saveBtn?.addEventListener('click', () => {{
                Plotly.downloadImage(plot, {{format: 'png', filename: 'heatmap'}});
            }});
            
            function applyColorscale(scale) {{
                const heatIdx = plot.data.findIndex(d => d.type === 'heatmap');
                if (heatIdx === -1) return;
                Plotly.restyle(plot, {{colorscale: [scale]}}, [heatIdx]);
            }}
            cmapSelect?.addEventListener('change', () => {{
                const val = cmapSelect.value;
                if (val) applyColorscale(val);
            }});
            cmapApply?.addEventListener('click', () => {{
                const txt = cmapCustom.value.trim();
                if (!txt) return;
                const parts = txt.split(',').map(s => s.trim()).filter(Boolean);
                if (parts.length) applyColorscale(parts);
            }});
            
            function updateTipColors() {{
                const tipIdx = plot.data.findIndex(d => d.name === 'vrm_tip_colors');
                if (tipIdx === -1 || !orderedIds) return;
                const colors = orderedIds.map(s => popColors[sampleToPop[s]] || '#888888');
                Plotly.restyle(plot, {{'marker.color': [colors]}}, [tipIdx]);
            }}
            
            if (popList) {{
                popList.querySelectorAll('.pop-item').forEach(item => {{
                    const colorInput = item.querySelector('input[type=\"color\"]');
                    const dot = item.querySelector('span:nth-of-type(1)');
                    colorInput?.addEventListener('input', (e) => {{
                        const val = e.target.value;
                        const pop = item.getAttribute('data-pop');
                        if (pop) popColors[pop] = val;
                        if (dot) dot.style.background = val;
                        updateTipColors();
                    }});
                }});
            }}
        }})();
        </script>
        """)
        
        html_text = output.read_text(encoding='utf-8')
        html_text = html_text.replace('</body>', panel_html + '</body>')
        output.write_text(html_text, encoding='utf-8')
        logger.info("Injected selection/control panel into Plotly heatmap HTML")
    
    return fig


def _add_population_legend_aligned(
    fig: plt.Figure,
    populations: List[str],
    pop_colors: Dict[str, str],
    legend_base_x: float,
    cbar_y: float,
    label_fontsize: int,
    tick_fontsize: int,
) -> None:
    """Add population legend aligned with colorbar (for clustered heatmap)."""
    legend_x = legend_base_x
    legend_y = 0.25
    legend_width = 0.06
    legend_height = 0.2
    
    legend_ax = fig.add_axes([legend_x, legend_y, legend_width, legend_height])
    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, len(populations))
    legend_ax.axis('off')
    
    for i, pop in enumerate(populations):
        color = pop_colors.get(pop, '#808080')
        y_pos = len(populations) - i - 1
        
        # Add colored rectangle
        rect = plt.Rectangle(
            (0.05, y_pos + 0.1), 0.25, 0.8,
            facecolor=color, edgecolor='black', linewidth=0.5
        )
        legend_ax.add_patch(rect)
        
        # Add population label
        legend_ax.text(
            0.4, y_pos + 0.5, pop,
            fontsize=tick_fontsize,
            verticalalignment='center',
            fontweight='bold'
        )


def _add_population_legend_simple(
    fig: plt.Figure,
    populations: List[str],
    pop_colors: Dict[str, str],
    fontsize: int,
    max_items: int = 15,
) -> None:
    """Add population legend (for simple heatmap without clustering)."""
    handles = []
    
    for pop in populations[:max_items]:
        color = pop_colors.get(pop, '#808080')
        patch = mpatches.Patch(color=color, label=pop)
        handles.append(patch)
    
    if len(populations) > max_items:
        extra_patch = mpatches.Patch(
            color='white',
            label=f'... +{len(populations) - max_items} more'
        )
        handles.append(extra_patch)
    
    fig.legend(
        handles=handles,
        loc='center left',
        bbox_to_anchor=(1.02, 0.5),
        fontsize=fontsize,
        title='Population',
        title_fontsize=fontsize + 1,
    )


def save_cluster_assignments(
    clusters: Dict[int, List[str]],
    output: Union[str, Path],
    rm: Optional[RelationshipMatrix] = None,
) -> None:
    """
    Save cluster assignments to file.
    
    Parameters
    ----------
    clusters : Dict[int, List[str]]
        Dictionary mapping cluster ID to list of samples.
    output : str or Path
        Output file path.
    rm : RelationshipMatrix, optional
        If provided, includes population info in output.
    """
    output = Path(output)
    
    logger.info(f"Saving cluster assignments to: {output}")
    
    with open(output, 'w') as f:
        if rm and rm.has_population:
            f.write("#Sample\tCluster\tPopulation\n")
        else:
            f.write("#Sample\tCluster\n")
        
        for cluster_id, samples in clusters.items():
            for sample in sorted(samples):
                if rm and rm.has_population:
                    pop = rm.get_population(sample) or "N/A"
                    f.write(f"{sample}\t{cluster_id}\t{pop}\n")
                else:
                    f.write(f"{sample}\t{cluster_id}\n")
    
    logger.info(f"Saved {sum(len(s) for s in clusters.values())} samples in {len(clusters)} clusters")
