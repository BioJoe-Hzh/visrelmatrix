"""
VisRelMatrix - Visualization toolkit for pairwise relationship/distance matrices.

A Python package for visualizing pairwise relationship matrices from population
genetics analyses, particularly designed for PLINK2 KING output.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

# Core data model
from .matrix import RelationshipMatrix

# IO functions
from .io import (
    read_square_matrix,
    read_sample_ids,
    read_population_file,
    read_king_pairwise,
    convert_pairwise_file,
    PAIRWISE_PRESETS,
    write_square_matrix,
    write_sample_ids,
)

# Heatmap visualization
from .heatmap import (
    plot_heatmap,
    plot_heatmap_plotly,
    get_cluster_assignments,
    save_cluster_assignments,
    perform_hierarchical_clustering,
)

# Tree visualization
from .tree import (
    plot_tree,
    build_nj_tree,
    save_tree_newick,
)

# Compare
from .compare import plot_compare

# Network visualization
from .network import (
    plot_network,
    filter_samples,
    filter_samples_greedy,
    build_network_graph,
)

# PCoA analysis
from .pcoa import (
    run_pcoa,
    save_pcoa_coordinates,
    plot_scree,
)

# Hybrid detection
from .hybrid import (
    detect_hybrids,
    save_hybrids,
    summarize_hybrids,
    get_hybrid_samples,
    HybridPair,
    KING_THRESHOLDS,
)

# Unrelated selection
from .unrelated import (
    filter_unrelated_samples,
    select_least_related_subset,
    downsize_by_population,
    plot_sample_max_kinship_boxplot,
    plot_kinship_vs_ibs0_before_after,
)

# Color utilities
from .colors import generate_population_colors, get_colormap

__all__ = [
    # Core classes
    "RelationshipMatrix",
    # IO functions
    "read_square_matrix",
    "read_sample_ids", 
    "read_population_file",
    "convert_pairwise_file",
    "read_king_pairwise",
    "PAIRWISE_PRESETS",
    # Heatmap
    "plot_heatmap",
    "plot_heatmap_plotly",
    "get_cluster_assignments",
    "save_cluster_assignments",
    "perform_hierarchical_clustering",
    # Tree
    "plot_tree",
    "build_nj_tree",
    "save_tree_newick",
    # Compare
    "plot_compare",
    # Network
    "plot_network",
    "filter_samples",
    "filter_samples_greedy",
    "build_network_graph",
    # PCoA
    "run_pcoa",
    "save_pcoa_coordinates",
    "plot_scree",
    # Hybrid detection
    "detect_hybrids",
    "save_hybrids",
    "summarize_hybrids",
    "get_hybrid_samples",
    "HybridPair",
    "KING_THRESHOLDS",
    # Unrelated
    "filter_unrelated_samples",
    "select_least_related_subset",
    "downsize_by_population",
    "plot_sample_max_kinship_boxplot",
    "plot_kinship_vs_ibs0_before_after",
    # Utilities
    "generate_population_colors",
    "get_colormap",
]
