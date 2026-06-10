"""
Command-line interface for VisRelMatrix.

Provides subcommands for heatmap, network, and PCoA visualization.
"""

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .matrix import RelationshipMatrix
from .heatmap import (
    plot_heatmap,
    plot_heatmap_plotly,
    get_cluster_assignments,
    save_cluster_assignments,
)
from .tree import plot_tree, save_tree_newick
from .network import plot_network, filter_samples
from .pcoa import run_pcoa, save_pcoa_coordinates, plot_scree
from .hybrid import detect_hybrids, save_hybrids, summarize_hybrids, get_hybrid_samples, KING_THRESHOLDS
from .compare import plot_compare
from .unrelated import (
    filter_unrelated_samples,
    downsize_by_population,
    random_downsize_by_population,
    plot_sample_max_kinship_boxplot,
    plot_kinship_vs_ibs0_before_after,
)
from .io import convert_pairwise_file, write_square_matrix, write_sample_ids, PAIRWISE_PRESETS

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s',
)
logger = logging.getLogger(__name__)


def _load_population_colors(
    inline_colors=None,
    color_file: str = None,
):
    """Load population color overrides from CLI options."""
    pop_colors = {}

    if color_file:
        with open(color_file, 'r') as f:
            for line_num, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    logger.warning(
                        f"Skipping invalid line {line_num} in color file: {raw_line.rstrip()}"
                    )
                    continue
                pop = parts[0]
                color = parts[1]
                pop_colors[pop] = color

    if inline_colors:
        for entry in inline_colors:
            if '=' not in entry:
                logger.warning(f"Skipping invalid --pop-color value (expected POP=COLOR): {entry}")
                continue
            pop, color = entry.split('=', 1)
            pop = pop.strip()
            color = color.strip()
            if not pop or not color:
                logger.warning(f"Skipping invalid --pop-color value (empty POP/COLOR): {entry}")
                continue
            pop_colors[pop] = color

    return pop_colors or None


def _load_downsize_targets(
    inline_targets=None,
    target_file: str = None,
):
    """Load population downsize targets from CLI options."""
    targets = {}

    if target_file:
        with open(target_file, 'r') as f:
            for line_num, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    logger.warning(
                        f"Skipping invalid line {line_num} in downsize file: {raw_line.rstrip()}"
                    )
                    continue
                pop = parts[0]
                try:
                    n = int(parts[1])
                except ValueError:
                    logger.warning(
                        f"Skipping invalid line {line_num} in downsize file (N is not int): "
                        f"{raw_line.rstrip()}"
                    )
                    continue
                targets[pop] = n

    if inline_targets:
        for entry in inline_targets:
            if '=' not in entry:
                logger.warning(f"Skipping invalid --downsize value (expected POP=N): {entry}")
                continue
            pop, n_str = entry.split('=', 1)
            pop = pop.strip()
            n_str = n_str.strip()
            if not pop or not n_str:
                logger.warning(f"Skipping invalid --downsize value (empty POP/N): {entry}")
                continue
            try:
                n = int(n_str)
            except ValueError:
                logger.warning(f"Skipping invalid --downsize value (N is not int): {entry}")
                continue
            targets[pop] = n

    return targets


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog='VisRelMatrix',
        description='Visualization toolkit for pairwise relationship/distance matrices (PLINK2 KING output)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Heatmap visualization
  VisRelMatrix heatmap input.king input.king.id -o heatmap.png --population-file pop.txt
  
  # Network visualization with filtering
  VisRelMatrix network input.king input.king.id -o network.html --threshold 0.0884
  
  # PCoA analysis
  VisRelMatrix pcoa input.king input.king.id -o pcoa.png --population-file pop.txt

For more information, see: https://github.com/yourusername/visrelmatrix
        """,
    )
    
    parser.add_argument(
        '-v', '--version',
        action='version',
        version=f'%(prog)s {__version__}',
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output',
    )
    
    # Create subparsers
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # ==================== Heatmap subcommand ====================
    heatmap_parser = subparsers.add_parser(
        'heatmap',
        help='Create a heatmap visualization',
        description='Create a clustered heatmap of the relationship matrix',
    )
    
    # Required arguments
    heatmap_parser.add_argument(
        'matrix_file',
        help='Input square matrix file (PLINK2 KING format)',
    )
    heatmap_parser.add_argument(
        'id_file',
        help='Sample ID file (.king.id format)',
    )
    
    # Matrix type
    heatmap_parser.add_argument(
        '--matrix-type',
        choices=['king', 'generic'],
        default='generic',
        help='Matrix type for preprocessing: king (clip to [0, 0.5]), generic (no preprocessing)',
    )
    
    # Output options
    heatmap_parser.add_argument(
        '-o', '--output',
        help='Output heatmap file (PNG, PDF, SVG)',
    )
    
    # Population
    heatmap_parser.add_argument(
        '--population-file',
        help='Tab-separated population assignment file',
    )
    
    # Clustering options
    heatmap_parser.add_argument(
        '--no-cluster',
        action='store_true',
        help='Disable hierarchical clustering',
    )
    heatmap_parser.add_argument(
        '--cluster-method',
        default='ward',
        choices=['ward', 'complete', 'average', 'single'],
        help='Linkage method for hierarchical clustering (default: ward)',
    )
    heatmap_parser.add_argument(
        '--n-clusters',
        type=int,
        help='Number of clusters to extract and save',
    )
    heatmap_parser.add_argument(
        '--cluster-output',
        help='Output file for cluster assignments',
    )
    
    # Visualization options
    heatmap_parser.add_argument(
        '--cmap',
        help='Colormap (default: auto-select based on data)',
    )
    heatmap_parser.add_argument(
        '--positive-only',
        action='store_true',
        help='Clip negative values to 0',
    )
    heatmap_parser.add_argument(
        '--show-labels',
        action='store_true',
        help='Show sample labels on axes',
    )
    heatmap_parser.add_argument(
        '--figsize',
        type=float,
        nargs=2,
        metavar=('WIDTH', 'HEIGHT'),
        help='Figure size in inches',
    )
    heatmap_parser.add_argument(
        '--title',
        help='Plot title',
    )
    heatmap_parser.add_argument(
        '--no-title',
        action='store_true',
        help='Suppress automatic title on the heatmap',
    )
    heatmap_parser.add_argument(
        '--dpi',
        type=int,
        default=300,
        help='Output resolution (default: 300)',
    )
    heatmap_parser.add_argument(
        '--plotly',
        action='store_true',
        help='Use Plotly interactive heatmap (saves HTML; supports selection)',
    )
    heatmap_parser.add_argument(
        '--plotly-colorscale',
        help='Plotly colorscale name or comma-separated colors (e.g., RdBu or "#0000ff,#ffffff,#ff0000")',
    )
    
    # Data transformation
    heatmap_parser.add_argument(
        '--normalize',
        choices=['minmax', 'symmetric', 'zscore'],
        help='Normalize matrix values',
    )
    heatmap_parser.add_argument(
        '--normalize-range',
        type=float,
        nargs=2,
        default=[0, 1],
        metavar=('MIN', 'MAX'),
        help='Target range for minmax normalization (default: 0 1)',
    )
    
    # ==================== Network subcommand ====================
    network_parser = subparsers.add_parser(
        'network',
        help='Create an interactive network visualization',
        description='Create an interactive HTML network visualization with sample filtering',
    )
    
    # Required arguments
    network_parser.add_argument(
        'matrix_file',
        help='Input square matrix file',
    )
    network_parser.add_argument(
        'id_file',
        help='Sample ID file',
    )
    
    # Matrix type
    network_parser.add_argument(
        '--matrix-type',
        choices=['king', 'generic'],
        default='generic',
        help='Matrix type for preprocessing: king (clip to [0, 0.5]), generic (no preprocessing)',
    )
    
    # Output options
    network_parser.add_argument(
        '-o', '--output',
        help='Output HTML file',
    )
    
    # Population
    network_parser.add_argument(
        '--population-file',
        help='Tab-separated population assignment file',
    )
    
    # Threshold
    network_parser.add_argument(
        '-t', '--threshold',
        type=float,
        required=True,
        help='Minimum value to show as edge (required)',
    )
    
    # Filtering options
    network_parser.add_argument(
        '--filter',
        action='store_true',
        help='Filter related samples and output filtered matrix',
    )
    network_parser.add_argument(
        '--filter-strategy',
        default='greedy',
        choices=['greedy', 'most_connections', 'least_connections', 'first', 'last'],
        help='Filtering strategy (default: greedy, PLINK2-style)',
    )
    network_parser.add_argument(
        '--filter-output',
        help='Output prefix for filtered matrix and ID files',
    )
    network_parser.add_argument(
        '--removed-output',
        help='Output file for list of removed samples',
    )
    
    # Visualization options
    network_parser.add_argument(
        '--height',
        default='900px',
        help='Visualization height (default: 900px)',
    )
    network_parser.add_argument(
        '--width',
        default='100%',
        help='Visualization width (default: 100%%)',
    )
    
    # ==================== PCoA subcommand ====================
    pcoa_parser = subparsers.add_parser(
        'pcoa',
        help='Perform Principal Coordinate Analysis',
        description='Perform PCoA and create a scatter plot',
    )
    
    # Required arguments
    pcoa_parser.add_argument(
        'matrix_file',
        help='Input square matrix file',
    )
    pcoa_parser.add_argument(
        'id_file',
        help='Sample ID file',
    )
    
    # Matrix type
    pcoa_parser.add_argument(
        '--matrix-type',
        choices=['king', 'generic'],
        default='generic',
        help='Matrix type for preprocessing: king (clip to [0, 0.5]), generic (no preprocessing)',
    )
    
    # Output options
    pcoa_parser.add_argument(
        '-o', '--output',
        help='Output plot file (PNG, PDF, SVG)',
    )
    pcoa_parser.add_argument(
        '--coords-output',
        help='Output file for PCoA coordinates (CSV)',
    )
    pcoa_parser.add_argument(
        '--scree-output',
        help='Output file for scree plot',
    )
    
    # Population
    pcoa_parser.add_argument(
        '--population-file',
        help='Tab-separated population assignment file',
    )
    pcoa_parser.add_argument(
        '--pop-color',
        action='append',
        metavar='POP=COLOR',
        help='Set population color (can be used multiple times), e.g. --pop-color EUR=#1f77b4',
    )
    pcoa_parser.add_argument(
        '--pop-color-file',
        help='Population color file (2 columns: POP COLOR; whitespace/tab separated)',
    )
    
    # PCoA options
    pcoa_parser.add_argument(
        '-n', '--n-components',
        type=int,
        default=2,
        help='Number of components (default: 2)',
    )
    
    # Visualization options
    pcoa_parser.add_argument(
        '--figsize',
        type=float,
        nargs=2,
        default=[10, 8],
        metavar=('WIDTH', 'HEIGHT'),
        help='Figure size in inches (default: 10 8)',
    )
    pcoa_parser.add_argument(
        '--title',
        help='Plot title',
    )
    pcoa_parser.add_argument(
        '--no-legend',
        action='store_true',
        help='Hide population legend',
    )
    pcoa_parser.add_argument(
        '--point-size',
        type=int,
        default=50,
        help='Size of scatter points (default: 50)',
    )
    pcoa_parser.add_argument(
        '--dpi',
        type=int,
        default=300,
        help='Output resolution (default: 300)',
    )
    
    # ==================== Hybrid subcommand ====================
    hybrid_parser = subparsers.add_parser(
        'hybrid',
        help='Detect cross-population related pairs (potential hybrids)',
        description='Detect sample pairs from different populations with close kinship relationships',
    )
    
    # Required arguments
    hybrid_parser.add_argument(
        'matrix_file',
        help='Input square matrix file (PLINK2 KING format)',
    )
    hybrid_parser.add_argument(
        'id_file',
        help='Sample ID file (.king.id format)',
    )
    hybrid_parser.add_argument(
        '--population-file',
        required=True,
        help='Tab-separated population assignment file (required)',
    )
    
    # Output options
    hybrid_parser.add_argument(
        '-o', '--output',
        help='Output file for hybrid pairs (TSV format)',
    )
    hybrid_parser.add_argument(
        '--summary-output',
        help='Output file for summary by population pair',
    )
    hybrid_parser.add_argument(
        '--samples-output',
        help='Output file for list of samples involved in hybrids',
    )

    # ==================== Unrelated subcommand ====================
    unrelated_parser = subparsers.add_parser(
        'unrelated',
        help='Keep unrelated samples and optional population-aware downsize',
        description='Remove close relatives and optionally downsize each population with least-related preference',
    )

    unrelated_parser.add_argument(
        'matrix_file',
        help='Input square matrix file (PLINK2 KING format)',
    )
    unrelated_parser.add_argument(
        'id_file',
        help='Sample ID file (.king.id format)',
    )
    unrelated_parser.add_argument(
        '--population-file',
        help='Tab-separated population assignment file (required for downsize)',
    )
    unrelated_parser.add_argument(
        '--matrix-type',
        choices=['king', 'generic'],
        default='generic',
        help='Matrix type for preprocessing: king (clip to [0, 0.5]), generic (no preprocessing)',
    )
    unrelated_parser.add_argument(
        '--max-related-degree',
        choices=['3rd_degree', '2nd_degree', '1st_degree', 'MZ_twin'],
        default='2nd_degree',
        help='Remove pairs at this degree or closer (default: 2nd_degree)',
    )
    unrelated_parser.add_argument(
        '--filter-strategy',
        default='greedy',
        choices=['greedy', 'most_connections', 'least_connections', 'first', 'last'],
        help='Unrelated filtering strategy (default: greedy, PLINK2-style)',
    )
    unrelated_parser.add_argument(
        '--downsize',
        action='append',
        metavar='POP=N',
        help='Target sample count for a population (can repeat), e.g. --downsize EUR=50',
    )
    unrelated_parser.add_argument(
        '--downsize-file',
        help='Population downsize file (2 columns: POP N; whitespace/tab separated)',
    )
    unrelated_parser.add_argument(
        '-o', '--output-prefix',
        default='unrelated',
        help='Output prefix for filtered matrix/ids and sample lists (default: unrelated)',
    )
    unrelated_parser.add_argument(
        '--kept-output',
        help='Output file for kept sample list (default: <prefix>_kept.txt)',
    )
    unrelated_parser.add_argument(
        '--removed-output',
        help='Output file for removed sample list (default: <prefix>_removed.txt)',
    )
    unrelated_parser.add_argument(
        '--boxplot-output',
        help='Output file for max-kinship boxplot (PNG, PDF, SVG)',
    )
    unrelated_parser.add_argument(
        '--kinship-ibs0-output',
        help='Output file for Kinship vs IBS0 scatter (kept pairs; PNG, PDF, SVG)',
    )
    unrelated_parser.add_argument(
        '--pairwise-file',
        help='KING pairwise file containing ID1/ID2/IBS0/Kinship (required for --kinship-ibs0-output)',
    )
    unrelated_parser.add_argument(
        '--pairwise-delimiter',
        help='Delimiter for pairwise file (default: whitespace auto parsing)',
    )
    unrelated_parser.add_argument(
        '--pair-id1-col',
        default='ID1',
        help='Pairwise file column name for first sample ID (default: ID1)',
    )
    unrelated_parser.add_argument(
        '--pair-id2-col',
        default='ID2',
        help='Pairwise file column name for second sample ID (default: ID2)',
    )
    unrelated_parser.add_argument(
        '--pair-ibs0-col',
        default='IBS0',
        help='Pairwise file column name for IBS0 (default: IBS0)',
    )
    unrelated_parser.add_argument(
        '--pair-kinship-col',
        default='Kinship',
        help='Pairwise file column name for kinship (default: Kinship)',
    )
    unrelated_parser.add_argument(
        '--pop-color',
        action='append',
        metavar='POP=COLOR',
        help='Set population color for boxplot points, e.g. --pop-color EUR=#1f77b4',
    )
    unrelated_parser.add_argument(
        '--pop-color-file',
        help='Population color file for boxplot (2 columns: POP COLOR)',
    )
    
    # Relationship degree options
    hybrid_parser.add_argument(
        '--min-degree',
        choices=['3rd_degree', '2nd_degree', '1st_degree', 'MZ_twin'],
        default='2nd_degree',
        help='Minimum relationship degree to detect (default: 2nd_degree)',
    )
    hybrid_parser.add_argument(
        '--max-degree',
        choices=['3rd_degree', '2nd_degree', '1st_degree', 'MZ_twin'],
        default='MZ_twin',
        help='Maximum relationship degree to detect (default: MZ_twin)',
    )
    hybrid_parser.add_argument(
        '--include-same-pop',
        action='store_true',
        help='Also include pairs from the same population',
    )
    
    # ==================== Compare subcommand ====================
    compare_parser = subparsers.add_parser(
        'compare',
        help='Compare two distance/relationship matrices',
        description='Compare pairwise values between two matrices using an interactive Plotly scatter plot',
    )
    
    compare_parser.add_argument(
        '--matrix1',
        required=True,
        help='First input square matrix file',
    )
    compare_parser.add_argument(
        '--id1',
        required=True,
        help='Sample ID file for the first matrix',
    )
    compare_parser.add_argument(
        '--matrix2',
        required=True,
        help='Second input square matrix file',
    )
    compare_parser.add_argument(
        '--id2',
        required=True,
        help='Sample ID file for the second matrix',
    )
    compare_parser.add_argument(
        '-o', '--output',
        default='compare.html',
        help='Output HTML file (default: compare.html)',
    )
    compare_parser.add_argument(
        '--population-file',
        help='Tab-separated population assignment file',
    )
    compare_parser.add_argument(
        '--title1',
        help='X-axis title (matrix 1)',
    )
    compare_parser.add_argument(
        '--title2',
        help='Y-axis title (matrix 2)',
    )
    compare_parser.add_argument(
        '--x-range',
        type=float,
        nargs=2,
        metavar=('MIN', 'MAX'),
        help='X-axis range for matrix 1 (min max)',
    )
    compare_parser.add_argument(
        '--y-range',
        type=float,
        nargs=2,
        metavar=('MIN', 'MAX'),
        help='Y-axis range for matrix 2 (min max)',
    )
    compare_parser.add_argument(
        '--color-file',
        help='Optional 3-column file (ID1 ID2 VALUE) to override point colors by VALUE',
    )
    compare_parser.add_argument(
        '--color-transform',
        choices=['none', 'abs', 'log1p', 'sqrt', 'square', 'zscore'],
        default='none',
        help='Transform for color values to amplify differences (default: none)',
    )
    compare_parser.add_argument(
        '--color-scale',
        help='Plotly colorscale name for VALUE coloring (default: auto)',
    )
    
    # ==================== Convert subcommand ====================
    convert_parser = subparsers.add_parser(
        'convert',
        help='Convert pairwise relationship format to square matrix',
        description='Convert pairwise relationship output (e.g., KING .kin) to square matrix format',
    )
    
    # Dynamic preset choices
    preset_choices = sorted(set(list(PAIRWISE_PRESETS.keys()) + [p.upper() for p in PAIRWISE_PRESETS.keys()]))
    preset_choices.append('custom')
    
    # Required arguments
    convert_parser.add_argument(
        'kin_file',
        help='Input pairwise relationship file',
    )
    convert_parser.add_argument(
        '-o', '--output',
        required=True,
        help='Output prefix for square matrix and ID file',
    )
    
    # Format preset
    convert_parser.add_argument(
        '--format',
        choices=preset_choices,
        default=preset_choices[0],
        help='Input format preset. Use built-in presets (e.g., king) or custom to specify columns manually.',
    )
    
    # Column name options
    convert_parser.add_argument(
        '--kinship-col',
        default='Kinship',
        help='Column containing the pairwise value (default: Kinship)',
    )
    convert_parser.add_argument(
        '--id1-col',
        default='ID1',
        help='Name of first sample ID column (default: ID1)',
    )
    convert_parser.add_argument(
        '--id2-col',
        default='ID2',
        help='Name of second sample ID column (default: ID2)',
    )
    
    # Custom value expression
    convert_parser.add_argument(
        '--value-expr',
        help='Optional pandas expression to compute the pairwise value (e.g., "1 - distance" or "Phi * 2")',
    )
    
    # File parsing options
    convert_parser.add_argument(
        '--delimiter',
        help='Field delimiter for the input table (default: auto-detect by pandas)',
    )
    
    # Diagonal value
    convert_parser.add_argument(
        '--diagonal',
        type=float,
        help='Value to place on the matrix diagonal (default: preset specific, else 0.0)',
    )
    
    # Output format options
    convert_parser.add_argument(
        '--precision',
        type=int,
        default=6,
        help='Number of decimal places for matrix values (default: 6)',
    )
    
    # ==================== Tree subcommand ====================
    tree_parser = subparsers.add_parser(
        'tree',
        help='Create a Neighbor-Joining tree visualization',
        description='Build and visualize a Neighbor-Joining (NJ) tree from the relationship matrix',
    )
    
    # Required arguments
    tree_parser.add_argument(
        'matrix_file',
        help='Input square matrix file',
    )
    tree_parser.add_argument(
        'id_file',
        help='Sample ID file',
    )
    
    # Output options
    tree_parser.add_argument(
        '-o', '--output',
        help='Output tree image file (PNG, PDF, SVG)',
    )
    tree_parser.add_argument(
        '--newick',
        help='Save tree in Newick format to this file',
    )
    
    # Population
    tree_parser.add_argument(
        '--population-file',
        help='Tab-separated population assignment file for coloring',
    )
    
    # Tree options
    tree_parser.add_argument(
        '--no-ladderize',
        action='store_true',
        help='Do not ladderize (sort) the tree',
    )
    tree_parser.add_argument(
        '--no-branch-length',
        action='store_true',
        help='Draw cladogram style (branches not proportional to length)',
    )
    
    # Rooting options
    tree_parser.add_argument(
        '--root',
        choices=['midpoint', 'outgroup'],
        help='Root the tree: midpoint (at longest path midpoint) or outgroup (specify with --outgroup)',
    )
    tree_parser.add_argument(
        '--outgroup',
        nargs='+',
        metavar='SAMPLE',
        help='Sample ID(s) to use as outgroup for rooting (requires --root outgroup)',
    )
    
    # Visualization options
    tree_parser.add_argument(
        '--figsize',
        type=float,
        nargs=2,
        metavar=('WIDTH', 'HEIGHT'),
        help='Figure size in inches (default: auto)',
    )
    tree_parser.add_argument(
        '--title',
        help='Plot title (default: auto-generated)',
    )
    tree_parser.add_argument(
        '--no-title',
        action='store_true',
        help='Suppress automatic title',
    )
    tree_parser.add_argument(
        '--dpi',
        type=int,
        default=300,
        help='Output resolution (default: 300)',
    )
    
    return parser


def cmd_heatmap(args) -> int:
    """Handle heatmap command."""
    logger.info(f"Loading matrix from {args.matrix_file}")
    
    # Load data
    rm = RelationshipMatrix.from_plink2(
        args.matrix_file,
        args.id_file,
        args.population_file,
    )
    
    logger.info(f"Loaded {rm}")
    
    # Note: For heatmap, --matrix-type king means display positive values only
    # but clustering should use original matrix (including negative values)
    # So we pass positive_only=True instead of preprocessing the matrix
    positive_only = args.positive_only or (args.matrix_type == 'king')
    
    # Apply normalization if requested
    if args.normalize:
        rm.normalize(
            method=args.normalize,
            target_range=tuple(args.normalize_range),
        )
    
    # Plotly interactive heatmap path
    if args.plotly:
        output = args.output or 'heatmap_plotly.html'
        plot_heatmap_plotly(
            rm,
            output=output,
            colorscale=args.plotly_colorscale,
            cmap=args.cmap,
            positive_only=positive_only,
            title="" if args.no_title else args.title,
            show_labels=args.show_labels,
            cluster=not args.no_cluster,
            cluster_method=args.cluster_method,
        )
        
        if output:
            logger.info(f"Plotly heatmap saved to: {output}")
        return 0
    
    # Create heatmap
    fig, linkage, clusters = plot_heatmap(
        rm,
        output=args.output,
        cluster=not args.no_cluster,
        cluster_method=args.cluster_method,
        n_clusters=args.n_clusters,
        cmap=args.cmap,
        positive_only=positive_only,
        show_labels=args.show_labels,
        figsize=tuple(args.figsize) if args.figsize else None,
        title="" if args.no_title else args.title,
        dpi=args.dpi,
    )
    
    # Save cluster assignments if requested
    if clusters and args.cluster_output:
        save_cluster_assignments(clusters, args.cluster_output, rm)
    
    if args.output:
        logger.info(f"Heatmap saved to: {args.output}")
    
    return 0


def cmd_network(args) -> int:
    """Handle network command."""
    logger.info(f"Loading matrix from {args.matrix_file}")
    
    # Load data
    rm = RelationshipMatrix.from_plink2(
        args.matrix_file,
        args.id_file,
        args.population_file,
    )
    
    logger.info(f"Loaded {rm}")
    
    # Apply KING preprocessing if specified
    if args.matrix_type == 'king':
        rm.normalize_king()
    
    # Create network visualization
    output = args.output or 'network.html'
    
    net = plot_network(
        rm,
        threshold=args.threshold,
        output=output,
        height=args.height,
        width=args.width,
    )
    
    if net:
        logger.info(f"Network saved to: {output}")
    
    # Perform filtering if requested
    if args.filter:
        remaining, removed = filter_samples(
            rm,
            threshold=args.threshold,
            strategy=args.filter_strategy,
        )
        
        logger.info(f"Filtering: kept {len(remaining)}, removed {len(removed)}")
        
        # Save removed samples
        if args.removed_output or args.filter_output:
            removed_file = args.removed_output or f"{args.filter_output}_removed.txt"
            
            with open(removed_file, 'w') as f:
                f.write("#Sample_ID\tPopulation\n")
                for sample in sorted(removed):
                    pop = rm.get_population(sample) or "N/A"
                    f.write(f"{sample}\t{pop}\n")
            
            logger.info(f"Removed samples saved to: {removed_file}")
        
        # Save filtered matrix
        if args.filter_output:
            filtered_rm = rm.subset(remaining)
            
            matrix_file = f"{args.filter_output}.king"
            id_file = f"{args.filter_output}.king.id"
            
            filtered_rm.save(matrix_file, id_file)
            logger.info(f"Filtered matrix saved to: {matrix_file}")
    
    return 0


def cmd_pcoa(args) -> int:
    """Handle PCoA command."""
    logger.info(f"Loading matrix from {args.matrix_file}")
    
    # Load data
    rm = RelationshipMatrix.from_plink2(
        args.matrix_file,
        args.id_file,
        args.population_file,
    )
    
    logger.info(f"Loaded {rm}")
    
    # Apply KING preprocessing if specified
    if args.matrix_type == 'king':
        rm.normalize_king()
    
    # Run PCoA
    return_coords = args.coords_output is not None
    pop_colors = _load_population_colors(args.pop_color, args.pop_color_file)
    
    result = run_pcoa(
        rm,
        n_components=args.n_components,
        output=args.output,
        pop_colors=pop_colors,
        figsize=tuple(args.figsize),
        title=args.title,
        show_legend=not args.no_legend,
        point_size=args.point_size,
        dpi=args.dpi,
        return_coords=return_coords,
    )
    
    if return_coords:
        fig, coords_df = result
        save_pcoa_coordinates(coords_df, args.coords_output)
        logger.info(f"Coordinates saved to: {args.coords_output}")
    
    # Create scree plot if requested
    if args.scree_output:
        plot_scree(rm, n_components=10, output=args.scree_output, dpi=args.dpi)
        logger.info(f"Scree plot saved to: {args.scree_output}")
    
    if args.output:
        logger.info(f"PCoA plot saved to: {args.output}")
    
    return 0


def cmd_hybrid(args) -> int:
    """Handle hybrid detection command."""
    logger.info(f"Loading matrix from {args.matrix_file}")
    
    # Load data with population file (required)
    rm = RelationshipMatrix.from_plink2(
        args.matrix_file,
        args.id_file,
        args.population_file,
    )
    
    logger.info(f"Loaded {rm}")
    
    # Print KING thresholds for reference
    logger.info("KING kinship thresholds:")
    for degree, (lower, upper) in KING_THRESHOLDS.items():
        upper_str = f"{upper:.4f}" if upper != float('inf') else "inf"
        logger.info(f"  {degree}: [{lower:.4f}, {upper_str})")
    
    # Detect hybrids
    hybrids = detect_hybrids(
        rm,
        min_degree=args.min_degree,
        max_degree=args.max_degree,
        exclude_same_pop=not args.include_same_pop,
    )
    
    if not hybrids:
        logger.info("No cross-population related pairs found.")
        return 0
    
    # Print summary to console
    logger.info(f"\nFound {len(hybrids)} cross-population related pairs:")
    
    # Count by relationship degree
    degree_counts = {}
    for pair in hybrids:
        degree_counts[pair.relationship] = degree_counts.get(pair.relationship, 0) + 1
    for degree, count in sorted(degree_counts.items()):
        logger.info(f"  {degree}: {count} pairs")
    
    # Save hybrid pairs
    if args.output:
        save_hybrids(hybrids, args.output)
    else:
        # Print to console if no output file
        print("\n# Cross-population related pairs")
        print("Sample1\tPopulation1\tSample2\tPopulation2\tKinship\tRelationship")
        for pair in hybrids:
            print(f"{pair.sample1}\t{pair.pop1}\t{pair.sample2}\t{pair.pop2}\t{pair.kinship:.6f}\t{pair.relationship}")
    
    # Save summary
    if args.summary_output:
        summary_df = summarize_hybrids(hybrids)
        summary_df.to_csv(args.summary_output, sep='\t', index=False)
        logger.info(f"Summary saved to: {args.summary_output}")
        
        # Also print summary to console
        print("\n# Summary by population pair:")
        print(summary_df.to_string(index=False))
    
    # Save samples involved in hybrids
    if args.samples_output:
        samples_by_pop = get_hybrid_samples(hybrids)
        with open(args.samples_output, 'w') as f:
            f.write("# Samples involved in cross-population relationships\n")
            f.write("Sample\tPopulation\n")
            for pop, samples in samples_by_pop.items():
                for sample in samples:
                    f.write(f"{sample}\t{pop}\n")
        logger.info(f"Sample list saved to: {args.samples_output}")
    
    return 0


def cmd_unrelated(args) -> int:
    """Handle unrelated command."""
    logger.info(f"Loading matrix from {args.matrix_file}")

    rm = RelationshipMatrix.from_plink2(
        args.matrix_file,
        args.id_file,
        args.population_file,
    )
    logger.info(f"Loaded {rm}")

    if args.matrix_type == 'king':
        rm.normalize_king()

    kept_after_filter, removed_filter, threshold = filter_unrelated_samples(
        rm,
        max_related_degree=args.max_related_degree,
        strategy=args.filter_strategy,
    )

    downsize_targets = _load_downsize_targets(args.downsize, args.downsize_file)
    if downsize_targets and not rm.has_population:
        logger.error("Downsize requires --population-file")
        return 1

    removed_downsize = []
    final_kept = kept_after_filter
    random_kept_for_plot = kept_after_filter
    if downsize_targets:
        final_kept, removed_downsize = downsize_by_population(
            rm,
            kept_after_filter,
            downsize_targets,
        )
        random_kept_for_plot, _ = random_downsize_by_population(
            rm,
            kept_after_filter,
            downsize_targets,
            seed=42,
        )

    removed_reason = {s: 'related_filter' for s in removed_filter}
    for s in removed_downsize:
        removed_reason[s] = 'downsize'
    all_removed = [s for s in rm.sample_ids if s in removed_reason]

    # Save filtered matrix
    output_prefix = Path(args.output_prefix)
    matrix_file = output_prefix.with_suffix('.king')
    id_file = output_prefix.with_suffix('.king.id')
    final_rm = rm.subset(final_kept)
    final_rm.save(matrix_file, id_file)

    # Save kept/removed lists
    kept_file = Path(args.kept_output) if args.kept_output else Path(f"{args.output_prefix}_kept.txt")
    removed_file = Path(args.removed_output) if args.removed_output else Path(f"{args.output_prefix}_removed.txt")

    with open(kept_file, 'w') as f:
        f.write("#Sample_ID\tPopulation\n")
        for s in final_kept:
            pop = rm.get_population(s) or "N/A"
            f.write(f"{s}\t{pop}\n")

    with open(removed_file, 'w') as f:
        f.write("#Sample_ID\tPopulation\tReason\n")
        for s in all_removed:
            pop = rm.get_population(s) or "N/A"
            f.write(f"{s}\t{pop}\t{removed_reason[s]}\n")

    # Optional QC plot: per-sample max kinship
    if args.boxplot_output:
        pop_colors = _load_population_colors(args.pop_color, args.pop_color_file)
        plot_sample_max_kinship_boxplot(
            rm,
            threshold=threshold,
            output=args.boxplot_output,
            pop_colors=pop_colors,
        )

    if args.kinship_ibs0_output:
        if not args.pairwise_file:
            logger.error("--pairwise-file is required when using --kinship-ibs0-output")
            return 1
        pop_colors = _load_population_colors(args.pop_color, args.pop_color_file)
        plot_kinship_vs_ibs0_before_after(
            rm,
            pairwise_file=args.pairwise_file,
            kept_samples=kept_after_filter,
            random_kept_samples=random_kept_for_plot,
            threshold=threshold,
            output=args.kinship_ibs0_output,
            pop_colors=pop_colors,
            id1_col=args.pair_id1_col,
            id2_col=args.pair_id2_col,
            ibs0_col=args.pair_ibs0_col,
            kinship_col=args.pair_kinship_col,
            delimiter=args.pairwise_delimiter,
        )

    logger.info("Unrelated selection complete")
    logger.info(f"Kinship threshold ({args.max_related_degree}): >= {threshold:.4f}")
    logger.info(f"Input samples: {rm.n_samples}")
    logger.info(f"Removed by relatedness filter: {len(removed_filter)}")
    logger.info(f"Removed by downsize: {len(removed_downsize)}")
    logger.info(f"Final kept samples: {len(final_kept)}")
    logger.info(f"Filtered matrix: {matrix_file}")
    logger.info(f"Filtered IDs: {id_file}")
    logger.info(f"Kept list: {kept_file}")
    logger.info(f"Removed list: {removed_file}")
    if args.boxplot_output:
        logger.info(f"Boxplot: {args.boxplot_output}")
    if args.kinship_ibs0_output:
        logger.info(f"Kinship vs IBS0 scatter: {args.kinship_ibs0_output}")

    if rm.has_population:
        before_counts = {}
        after_counts = {}
        for s in rm.sample_ids:
            p = rm.get_population(s) or "Unknown"
            before_counts[p] = before_counts.get(p, 0) + 1
        for s in final_kept:
            p = rm.get_population(s) or "Unknown"
            after_counts[p] = after_counts.get(p, 0) + 1

        logger.info("Per-population counts (before -> after):")
        for pop in sorted(set(before_counts.keys()) | set(after_counts.keys())):
            logger.info(f"  {pop}: {before_counts.get(pop, 0)} -> {after_counts.get(pop, 0)}")

    return 0


def cmd_convert(args) -> int:
    """Handle convert command."""
    # Normalize format name
    format_name = args.format.lower()
    
    logger.info(f"Converting pairwise format from {args.kin_file}")
    logger.info(f"  Using format preset: {format_name}")
    logger.info(f"  Columns: {args.id1_col} / {args.id2_col}; value: {args.value_expr or args.kinship_col}")
    
    # Read the pairwise file and build matrix
    try:
        matrix, sample_ids = convert_pairwise_file(
            args.kin_file,
            format_name=format_name,
            id1_col=args.id1_col,
            id2_col=args.id2_col,
            value_col=args.kinship_col,
            value_expr=args.value_expr,
            delimiter=args.delimiter,
            diagonal_value=args.diagonal,
        )
    except Exception as e:
        logger.error(f"Failed to read/convert pairwise file: {e}")
        return 1
    
    # Prepare output filenames
    output_prefix = Path(args.output)
    matrix_file = output_prefix.with_suffix('.king')
    id_file = output_prefix.with_suffix('.king.id')
    
    # Write square matrix
    try:
        write_square_matrix(
            matrix,
            matrix_file,
            delimiter='\t',
            precision=args.precision,
        )
        logger.info(f"Square matrix saved to: {matrix_file}")
    except Exception as e:
        logger.error(f"Failed to write matrix file: {e}")
        return 1
    
    # Write sample IDs
    try:
        write_sample_ids(sample_ids, id_file)
        logger.info(f"Sample IDs saved to: {id_file}")
    except Exception as e:
        logger.error(f"Failed to write ID file: {e}")
        return 1
    
    logger.info("Conversion completed successfully!")
    return 0


def cmd_compare(args) -> int:
    """Handle compare command."""
    logger.info("Loading matrices for comparison")
    
    fig = plot_compare(
        args.matrix1,
        args.id1,
        args.matrix2,
        args.id2,
        output=args.output,
        population_file=args.population_file,
        title1=args.title1,
        title2=args.title2,
        x_range=tuple(args.x_range) if args.x_range else None,
        y_range=tuple(args.y_range) if args.y_range else None,
        color_file=args.color_file,
        color_transform=args.color_transform,
        color_scale=args.color_scale,
    )
    
    if args.output:
        logger.info(f"Comparison plot saved to: {args.output}")
    
    return 0


def cmd_tree(args) -> int:
    """Handle tree command."""
    logger.info(f"Loading matrix from {args.matrix_file}")
    
    # Load data
    rm = RelationshipMatrix.from_plink2(
        args.matrix_file,
        args.id_file,
        args.population_file,
    )
    
    logger.info(f"Loaded {rm}")
    
    # Validate rooting options
    if args.root == 'outgroup' and not args.outgroup:
        logger.error("--outgroup is required when using --root outgroup")
        return 1
    
    # Build and plot tree
    fig, tree = plot_tree(
        rm,
        output=args.output,
        ladderize=not args.no_ladderize,
        show_branch_length=not args.no_branch_length,
        root_method=args.root,
        outgroup=args.outgroup,
        figsize=tuple(args.figsize) if args.figsize else None,
        title="" if args.no_title else args.title,
        dpi=args.dpi,
    )
    
    if args.output:
        logger.info(f"Tree image saved to: {args.output}")
    
    # Save Newick format if requested
    if args.newick:
        save_tree_newick(tree, args.newick)
        logger.info(f"Newick tree saved to: {args.newick}")
    
    return 0


def main() -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Dispatch to subcommand
    if args.command == 'heatmap':
        return cmd_heatmap(args)
    elif args.command == 'network':
        return cmd_network(args)
    elif args.command == 'pcoa':
        return cmd_pcoa(args)
    elif args.command == 'hybrid':
        return cmd_hybrid(args)
    elif args.command == 'unrelated':
        return cmd_unrelated(args)
    elif args.command == 'convert':
        return cmd_convert(args)
    elif args.command == 'compare':
        return cmd_compare(args)
    elif args.command == 'tree':
        return cmd_tree(args)
    else:
        parser.print_help()
        return 1


if __name__ == '__main__':
    sys.exit(main())
