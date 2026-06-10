"""
Tree visualization module for relationship matrices.

Provides Neighbor-Joining tree construction and visualization.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Optional Bio.Phylo for Neighbor-Joining tree
try:
    from Bio import Phylo
    from Bio.Phylo.TreeConstruction import DistanceTreeConstructor, DistanceMatrix as BioDistanceMatrix
    HAS_BIOPYTHON = True
except ImportError:
    HAS_BIOPYTHON = False

from .matrix import RelationshipMatrix
from .colors import generate_population_colors

logger = logging.getLogger(__name__)


def build_nj_tree(
    matrix: np.ndarray,
    sample_ids: List[str],
    ladderize: bool = True,
    root_method: Optional[str] = None,
    outgroup: Optional[Union[str, List[str]]] = None,
) -> "Phylo.BaseTree.Tree":
    """
    Build a Neighbor-Joining tree from a relationship matrix.
    
    Parameters
    ----------
    matrix : np.ndarray
        Square relationship/distance matrix.
    sample_ids : List[str]
        Sample identifiers for tree labels.
    ladderize : bool, default True
        Whether to ladderize (sort) the tree for better visualization.
    root_method : str, optional
        Rooting method: 'midpoint' or 'outgroup'. If None, tree is unrooted.
    outgroup : str or List[str], optional
        Sample ID(s) to use as outgroup for rooting. Required if root_method='outgroup'.
    
    Returns
    -------
    Bio.Phylo.BaseTree.Tree
        Neighbor-Joining phylogenetic tree.
    
    Raises
    ------
    ImportError
        If Biopython is not installed.
    """
    if not HAS_BIOPYTHON:
        raise ImportError(
            "Biopython is required for Neighbor-Joining tree. "
            "Install with: pip install biopython"
        )
    
    logger.info("Building Neighbor-Joining tree")
    
    # Convert relationship to distance (1 - value for similarity-based)
    distance_matrix = 1 - matrix
    
    # Ensure positive and symmetric
    distance_matrix = np.maximum(distance_matrix, 0)
    distance_matrix = (distance_matrix + distance_matrix.T) / 2
    np.fill_diagonal(distance_matrix, 0)
    
    # Create Bio.Phylo DistanceMatrix (lower triangular format)
    n = len(sample_ids)
    dm_data = []
    for i in range(n):
        row = [distance_matrix[i, j] for j in range(i + 1)]
        dm_data.append(row)
    
    bio_dm = BioDistanceMatrix(names=sample_ids, matrix=dm_data)
    
    # Build NJ tree
    constructor = DistanceTreeConstructor()
    nj_tree = constructor.nj(bio_dm)
    
    # Root the tree if requested
    if root_method == 'midpoint':
        nj_tree = _root_midpoint(nj_tree)
        logger.info("Tree rooted at midpoint")
    elif root_method == 'outgroup':
        if outgroup is None:
            raise ValueError("outgroup must be specified when root_method='outgroup'")
        nj_tree = _root_outgroup(nj_tree, outgroup)
        logger.info(f"Tree rooted with outgroup: {outgroup}")
    
    # Ladderize tree for better visualization
    if ladderize:
        nj_tree.ladderize(reverse=True)
        logger.info("Tree ladderized")
    
    logger.info("Neighbor-Joining tree constructed")
    return nj_tree


def _root_midpoint(tree: "Phylo.BaseTree.Tree") -> "Phylo.BaseTree.Tree":
    """
    Root tree at midpoint of longest path.
    """
    # Find all terminals
    terminals = list(tree.get_terminals())
    
    # Find longest path between any two terminals
    max_dist = 0
    farthest_pair = (None, None)
    
    for i, t1 in enumerate(terminals):
        for t2 in terminals[i+1:]:
            dist = tree.distance(t1, t2)
            if dist > max_dist:
                max_dist = dist
                farthest_pair = (t1, t2)
    
    if farthest_pair[0] is None:
        logger.warning("Could not find farthest pair for midpoint rooting")
        return tree
    
    # Get path between farthest pair
    t1, t2 = farthest_pair
    
    # Find the midpoint along this path
    # We need to find the clade that would be at the midpoint
    target_dist = max_dist / 2
    
    # Walk from t1 toward t2 and find where midpoint is
    path = tree.get_path(t1, t2)
    if not path:
        # Fallback: root on first terminal
        tree.root_with_outgroup(t1)
        return tree
    
    cumulative = 0
    for clade in path:
        branch_len = clade.branch_length or 0
        if cumulative + branch_len >= target_dist:
            # Root at this clade
            tree.root_with_outgroup(clade)
            return tree
        cumulative += branch_len
    
    # Fallback: root on last clade in path
    tree.root_with_outgroup(path[-1])
    return tree


def _root_outgroup(
    tree: "Phylo.BaseTree.Tree",
    outgroup: Union[str, List[str]],
) -> "Phylo.BaseTree.Tree":
    """
    Root tree using specified outgroup(s).
    """
    if isinstance(outgroup, str):
        outgroup = [outgroup]
    
    # Find outgroup terminal(s)
    terminals = {t.name: t for t in tree.get_terminals()}
    
    outgroup_clades = []
    for og in outgroup:
        if og in terminals:
            outgroup_clades.append(terminals[og])
        else:
            logger.warning(f"Outgroup sample '{og}' not found in tree")
    
    if not outgroup_clades:
        raise ValueError(f"No valid outgroup samples found: {outgroup}")
    
    if len(outgroup_clades) == 1:
        # Single outgroup
        tree.root_with_outgroup(outgroup_clades[0])
    else:
        # Multiple outgroups - find their common ancestor
        # Root with the first one, then the tree will be reoriented
        tree.root_with_outgroup(outgroup_clades)
    
    return tree


def save_tree_newick(
    tree: "Phylo.BaseTree.Tree",
    output: Union[str, Path],
) -> None:
    """
    Save tree in Newick format.
    
    Parameters
    ----------
    tree : Bio.Phylo.BaseTree.Tree
        The tree to save.
    output : str or Path
        Output file path.
    """
    if not HAS_BIOPYTHON:
        raise ImportError("Biopython is required for tree operations.")
    
    output = Path(output)
    Phylo.write(tree, str(output), 'newick')
    logger.info(f"Tree saved to {output}")


def plot_tree(
    rm: RelationshipMatrix,
    output: Optional[Union[str, Path]] = None,
    method: str = 'nj',
    ladderize: bool = True,
    show_branch_length: bool = True,
    root_method: Optional[str] = None,
    outgroup: Optional[Union[str, List[str]]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    dpi: int = 300,
) -> Tuple[plt.Figure, "Phylo.BaseTree.Tree"]:
    """
    Create a tree visualization from a relationship matrix.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix to build tree from.
    output : str or Path, optional
        Output file path (PNG, PDF, SVG supported).
    method : str, default 'nj'
        Tree building method. Currently only 'nj' (Neighbor-Joining) supported.
    ladderize : bool, default True
        Whether to ladderize the tree.
    show_branch_length : bool, default True
        Whether to draw branches proportional to length.
    root_method : str, optional
        Rooting method: 'midpoint' or 'outgroup'. If None, tree is unrooted.
    outgroup : str or List[str], optional
        Sample ID(s) to use as outgroup. Required if root_method='outgroup'.
    figsize : Tuple[float, float], optional
        Figure size in inches. If None, auto-calculated.
    title : str, optional
        Plot title. If None, auto-generated.
    dpi : int, default 300
        Output resolution.
    
    Returns
    -------
    Tuple[plt.Figure, Bio.Phylo.BaseTree.Tree]
        - Matplotlib Figure object
        - The constructed tree
    """
    if not HAS_BIOPYTHON:
        raise ImportError(
            "Biopython is required for tree visualization. "
            "Install with: pip install biopython"
        )
    
    matrix = rm.matrix.copy()
    sample_ids = rm.sample_ids
    n_samples = rm.n_samples
    
    # Build tree
    if method == 'nj':
        tree = build_nj_tree(
            matrix, sample_ids, 
            ladderize=ladderize,
            root_method=root_method,
            outgroup=outgroup,
        )
    else:
        raise ValueError(f"Unknown tree method: {method}. Use 'nj'.")
    
    # Calculate figure size
    if figsize is None:
        height = max(8, n_samples * 0.15)
        height = min(height, 40)  # Max height
        figsize = (12, height)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get population colors if available
    pop_colors = None
    sample_to_pop = None
    if rm.has_population:
        pop_colors = generate_population_colors(rm.populations)
        sample_to_pop = rm.sample_to_pop
    
    # Draw tree
    _draw_tree(
        ax, tree, 
        pop_colors=pop_colors,
        sample_to_pop=sample_to_pop,
        show_branch_length=show_branch_length,
    )
    
    # Add title
    if title is None:
        method_name = "Neighbor-Joining" if method == 'nj' else method.upper()
        title = f"{method_name} Tree (n={n_samples})"
    
    if title != "":
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Add population legend if available
    if pop_colors and rm.populations:
        _add_tree_legend(ax, rm.populations, pop_colors)
    
    plt.tight_layout()
    
    # Save if output path provided
    if output:
        output = Path(output)
        logger.info(f"Saving tree to: {output}")
        fig.savefig(output, dpi=dpi, bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.close(fig)
    else:
        plt.show()
    
    return fig, tree


def _draw_tree(
    ax: plt.Axes,
    tree: "Phylo.BaseTree.Tree",
    pop_colors: Optional[Dict[str, str]] = None,
    sample_to_pop: Optional[Dict[str, str]] = None,
    show_branch_length: bool = True,
) -> None:
    """
    Draw a phylogenetic tree on matplotlib axes.
    
    Uses rectangular (cladogram) style with tips on the right.
    """
    if not HAS_BIOPYTHON:
        return
    
    # Get all terminals (leaves) in tree traversal order
    terminals = list(tree.get_terminals())
    n_terminals = len(terminals)
    
    # Assign y-positions to terminals (0, 1, 2, ...)
    terminal_y = {term.name: i for i, term in enumerate(terminals)}
    
    # Calculate x-positions (depths) for all clades
    def get_x_positions(clade, x=0):
        """Calculate x position for each clade based on branch length."""
        positions = {id(clade): x}
        if clade.clades:
            for child in clade.clades:
                if show_branch_length and child.branch_length:
                    child_x = x + child.branch_length
                else:
                    child_x = x + 1
                positions.update(get_x_positions(child, child_x))
        return positions
    
    x_positions = get_x_positions(tree.root)
    
    # Calculate y-positions for internal nodes (mean of children)
    def get_y_position(clade):
        if clade.is_terminal():
            return terminal_y.get(clade.name, 0)
        else:
            child_ys = [get_y_position(child) for child in clade.clades]
            return np.mean(child_ys)
    
    y_positions = {}
    for clade in tree.find_clades():
        y_positions[id(clade)] = get_y_position(clade)
    
    # Find max x for label positioning
    max_x = max(x_positions.values())
    
    # Draw branches
    line_color = '#333333'
    line_width = 1.0
    
    def draw_clade(clade):
        x = x_positions[id(clade)]
        y = y_positions[id(clade)]
        
        if clade.clades:
            for child in clade.clades:
                cx = x_positions[id(child)]
                cy = y_positions[id(child)]
                
                # Draw L-shaped connector: horizontal at parent, then vertical to child
                ax.plot([x, x], [y, cy], color=line_color, linewidth=line_width, 
                       solid_capstyle='round', zorder=1)
                ax.plot([x, cx], [cy, cy], color=line_color, linewidth=line_width,
                       solid_capstyle='round', zorder=1)
                
                draw_clade(child)
    
    draw_clade(tree.root)
    
    # Draw terminal labels with population colors
    label_offset = max_x * 0.02
    
    for terminal in terminals:
        x = x_positions[id(terminal)]
        y = y_positions[id(terminal)]
        name = terminal.name
        
        # Get color from population
        if pop_colors and sample_to_pop:
            pop = sample_to_pop.get(name, '')
            color = pop_colors.get(pop, '#333333')
        else:
            color = '#333333'
        
        # Draw colored marker at tip
        ax.plot(x, y, 'o', color=color, markersize=4, zorder=2)
        
        # Draw label
        ax.text(x + label_offset, y, name, fontsize=8, va='center', ha='left',
               color=color, zorder=3)
    
    # Configure axes
    ax.set_xlim(-max_x * 0.05, max_x * 1.3)
    ax.set_ylim(-0.5, n_terminals - 0.5)
    ax.invert_yaxis()  # Top to bottom
    
    # Remove spines and ticks
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_yticks([])
    
    # Add scale bar
    if show_branch_length:
        ax.set_xlabel('Distance', fontsize=10)
    else:
        ax.spines['bottom'].set_visible(False)
        ax.set_xticks([])


def _add_tree_legend(
    ax: plt.Axes,
    populations: List[str],
    pop_colors: Dict[str, str],
    max_items: int = 20,
) -> None:
    """Add population legend to tree plot."""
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
    
    ax.legend(
        handles=handles,
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=8,
        title='Population',
        title_fontsize=9,
        frameon=True,
    )
