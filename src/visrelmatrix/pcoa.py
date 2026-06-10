"""
Principal Coordinate Analysis (PCoA) module.

Provides PCoA dimensionality reduction for relationship/distance matrices
with visualization capabilities.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import MDS

from .matrix import RelationshipMatrix
from .colors import generate_population_colors

logger = logging.getLogger(__name__)


def run_pcoa(
    rm: RelationshipMatrix,
    n_components: int = 2,
    output: Optional[Union[str, Path]] = None,
    pop_colors: Optional[Dict[str, str]] = None,
    figsize: Tuple[float, float] = (10, 8),
    title: Optional[str] = None,
    show_legend: bool = True,
    point_size: int = 50,
    alpha: float = 0.8,
    dpi: int = 300,
    return_coords: bool = False,
) -> Union[plt.Figure, Tuple[plt.Figure, pd.DataFrame]]:
    """
    Perform Principal Coordinate Analysis (PCoA) and create a scatter plot.
    
    PCoA (also known as Classical Multidimensional Scaling) finds a low-dimensional
    representation of the samples that preserves pairwise distances.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix.
    n_components : int, default 2
        Number of components to extract (typically 2 for visualization).
    output : str or Path, optional
        Output file path for the plot (PNG, PDF, SVG).
    pop_colors : Dict[str, str], optional
        Custom population-to-color mapping (e.g., {'EUR': '#1f77b4'}).
        Any populations not provided will use auto-generated colors.
    figsize : Tuple[float, float], default (10, 8)
        Figure size in inches.
    title : str, optional
        Plot title. If None, auto-generated.
    show_legend : bool, default True
        Whether to show population legend.
    point_size : int, default 50
        Size of scatter points.
    alpha : float, default 0.8
        Transparency of points.
    dpi : int, default 300
        Output resolution.
    return_coords : bool, default False
        Whether to also return the coordinates DataFrame.
    
    Returns
    -------
    plt.Figure or Tuple[plt.Figure, pd.DataFrame]
        - Matplotlib Figure object
        - If return_coords=True, also returns DataFrame with coordinates
    
    Notes
    -----
    For kinship matrices (similarity), the matrix is converted to distance
    using: distance = 1 - kinship
    
    Negative eigenvalues are handled by taking absolute values, which is
    a common approach for non-Euclidean distance matrices.
    
    Examples
    --------
    >>> fig = run_pcoa(rm, output="pcoa.png")
    
    >>> fig, coords = run_pcoa(rm, return_coords=True)
    >>> coords.to_csv("pcoa_coordinates.csv")
    """
    logger.info(f"Running PCoA with {n_components} components")
    
    # Get matrix data
    matrix = rm.matrix
    sample_ids = rm.sample_ids
    n_samples = rm.n_samples
    
    # Convert relationship/similarity to distance
    # For kinship: distance = 1 - kinship
    distance_matrix = 1 - matrix
    
    # Ensure valid distance matrix
    distance_matrix = np.maximum(distance_matrix, 0)
    distance_matrix = (distance_matrix + distance_matrix.T) / 2
    np.fill_diagonal(distance_matrix, 0)
    
    # Perform PCoA using MDS with precomputed distances
    logger.info("Computing PCoA coordinates...")
    
    mds = MDS(
        n_components=n_components,
        dissimilarity='precomputed',
        random_state=42,
        normalized_stress='auto',
    )
    
    coords = mds.fit_transform(distance_matrix)
    
    # Calculate variance explained (approximate for MDS)
    # Using eigenvalue-based estimation
    stress = mds.stress_
    logger.info(f"MDS stress: {stress:.4f}")
    
    # Create coordinates DataFrame
    coord_columns = [f'PC{i+1}' for i in range(n_components)]
    coords_df = pd.DataFrame(
        coords,
        index=sample_ids,
        columns=coord_columns,
    )
    
    # Add population info
    if rm.has_population:
        coords_df['Population'] = [rm.get_population(s) or 'Unknown' for s in sample_ids]
    
    # Create plot
    logger.info("Creating PCoA plot...")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    if rm.has_population:
        # Plot by population with colors
        pop_colors = generate_population_colors(
            rm.populations,
            custom_colors=pop_colors,
        )
        
        for pop in rm.populations:
            mask = coords_df['Population'] == pop
            if mask.sum() > 0:
                ax.scatter(
                    coords_df.loc[mask, 'PC1'],
                    coords_df.loc[mask, 'PC2'],
                    c=pop_colors[pop],
                    label=pop,
                    s=point_size,
                    alpha=alpha,
                    edgecolors='white',
                    linewidths=0.5,
                )
        
        # Handle Unknown population
        unknown_mask = coords_df['Population'] == 'Unknown'
        if unknown_mask.sum() > 0:
            ax.scatter(
                coords_df.loc[unknown_mask, 'PC1'],
                coords_df.loc[unknown_mask, 'PC2'],
                c='#808080',
                label='Unknown',
                s=point_size,
                alpha=alpha,
                edgecolors='white',
                linewidths=0.5,
            )
        
        if show_legend:
            # Position legend outside plot
            ax.legend(
                bbox_to_anchor=(1.02, 1),
                loc='upper left',
                fontsize=9,
                title='Population',
                title_fontsize=10,
            )
    else:
        # Single color for all points
        ax.scatter(
            coords_df['PC1'],
            coords_df['PC2'],
            c='#377EB8',
            s=point_size,
            alpha=alpha,
            edgecolors='white',
            linewidths=0.5,
        )
    
    # Labels and title
    ax.set_xlabel('PC1', fontsize=12)
    ax.set_ylabel('PC2', fontsize=12)
    
    if title is None:
        title = f'PCoA of Relationship Matrix (n={n_samples})'
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    
    plt.tight_layout()
    
    # Save or show
    if output:
        output = Path(output)
        logger.info(f"Saving PCoA plot to: {output}")
        fig.savefig(output, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    else:
        plt.show()
    
    # Print summary
    print(f"\n{'='*50}")
    print("PCoA SUMMARY")
    print('='*50)
    print(f"Samples: {n_samples}")
    print(f"Components: {n_components}")
    print(f"Stress: {stress:.4f}")
    if rm.has_population:
        print(f"Populations: {len(rm.populations)}")
    print('='*50 + "\n")
    
    if return_coords:
        return fig, coords_df
    else:
        return fig


def save_pcoa_coordinates(
    coords_df: pd.DataFrame,
    output: Union[str, Path],
) -> None:
    """
    Save PCoA coordinates to file.
    
    Parameters
    ----------
    coords_df : pd.DataFrame
        DataFrame with PCoA coordinates (from run_pcoa with return_coords=True).
    output : str or Path
        Output file path (CSV or TSV).
    
    Examples
    --------
    >>> fig, coords = run_pcoa(rm, return_coords=True)
    >>> save_pcoa_coordinates(coords, "pcoa_coords.csv")
    """
    output = Path(output)
    
    logger.info(f"Saving PCoA coordinates to: {output}")
    
    if output.suffix.lower() == '.tsv':
        coords_df.to_csv(output, sep='\t')
    else:
        coords_df.to_csv(output)
    
    logger.info(f"Saved coordinates for {len(coords_df)} samples")


def pcoa_eigenvalues(
    rm: RelationshipMatrix,
    n_components: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate PCoA eigenvalues and explained variance.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix.
    n_components : int, optional
        Number of components to return. If None, returns all.
    
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        - Eigenvalues (sorted descending)
        - Proportion of variance explained
    
    Examples
    --------
    >>> eigenvalues, variance_explained = pcoa_eigenvalues(rm)
    >>> print(f"PC1 explains {variance_explained[0]*100:.1f}% of variance")
    """
    logger.info("Computing PCoA eigenvalues...")
    
    # Get distance matrix
    matrix = rm.matrix
    distance_matrix = 1 - matrix
    distance_matrix = np.maximum(distance_matrix, 0)
    distance_matrix = (distance_matrix + distance_matrix.T) / 2
    np.fill_diagonal(distance_matrix, 0)
    
    n = len(distance_matrix)
    
    # Double centering
    D_squared = distance_matrix ** 2
    
    # Centering matrix
    J = np.eye(n) - np.ones((n, n)) / n
    
    # Centered inner product matrix
    B = -0.5 * J @ D_squared @ J
    
    # Eigendecomposition
    eigenvalues, _ = np.linalg.eigh(B)
    
    # Sort descending
    eigenvalues = eigenvalues[::-1]
    
    # Handle negative eigenvalues
    eigenvalues = np.abs(eigenvalues)
    
    # Calculate variance explained
    total_variance = np.sum(eigenvalues)
    variance_explained = eigenvalues / total_variance if total_variance > 0 else eigenvalues
    
    if n_components is not None:
        eigenvalues = eigenvalues[:n_components]
        variance_explained = variance_explained[:n_components]
    
    logger.info(f"Top eigenvalues: {eigenvalues[:5]}")
    logger.info(f"Top variance explained: {variance_explained[:5]}")
    
    return eigenvalues, variance_explained


def plot_scree(
    rm: RelationshipMatrix,
    n_components: int = 10,
    output: Optional[Union[str, Path]] = None,
    figsize: Tuple[float, float] = (8, 6),
    dpi: int = 300,
) -> plt.Figure:
    """
    Create a scree plot showing variance explained by each PC.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix.
    n_components : int, default 10
        Number of components to show.
    output : str or Path, optional
        Output file path.
    figsize : Tuple[float, float], default (8, 6)
        Figure size.
    dpi : int, default 300
        Output resolution.
    
    Returns
    -------
    plt.Figure
        Matplotlib Figure object.
    """
    logger.info("Creating scree plot...")
    
    eigenvalues, variance_explained = pcoa_eigenvalues(rm, n_components)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x = range(1, len(eigenvalues) + 1)
    
    # Bar plot
    ax.bar(x, variance_explained * 100, color='#377EB8', alpha=0.7, edgecolor='black')
    
    # Cumulative line
    cumulative = np.cumsum(variance_explained) * 100
    ax2 = ax.twinx()
    ax2.plot(x, cumulative, 'r-o', linewidth=2, markersize=6)
    ax2.set_ylabel('Cumulative Variance (%)', color='red', fontsize=11)
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.set_ylim(0, 105)
    
    # Labels
    ax.set_xlabel('Principal Component', fontsize=12)
    ax.set_ylabel('Variance Explained (%)', fontsize=12)
    ax.set_title('PCoA Scree Plot', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    
    plt.tight_layout()
    
    if output:
        output = Path(output)
        logger.info(f"Saving scree plot to: {output}")
        fig.savefig(output, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    else:
        plt.show()
    
    return fig
