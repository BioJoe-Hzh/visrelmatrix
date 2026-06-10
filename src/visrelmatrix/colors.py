"""
Color utilities for visualization.

Provides population color generation and colormap selection.
"""

from typing import Dict, List, Optional

import numpy as np


# Highly distinguishable matte color palette (20 colors)
# Elegant, muted tones that are easy to distinguish
DISTINCT_COLORS = [
    '#5B8FA8',  # Steel Blue (matte)
    '#D4A574',  # Warm Sand
    '#7BA088',  # Sage Green
    '#B07AA1',  # Dusty Purple
    '#D6756E',  # Terracotta
    '#6B9AC4',  # Slate Blue
    '#E5B181',  # Soft Apricot
    '#8CB369',  # Moss Green
    '#9B6B8E',  # Mauve
    '#C4A35A',  # Antique Gold
    '#5A9178',  # Teal Green
    '#C08497',  # Dusty Rose
    '#7C9885',  # Eucalyptus
    '#A67B5B',  # Cocoa Brown
    '#6A8EAE',  # Denim Blue
    '#D4956A',  # Burnt Sienna
    '#8B9DC3',  # Periwinkle
    '#88AB75',  # Olive Green
    '#BF8F8F',  # Rose Taupe
    '#5D8AA8',  # Air Force Blue
]


def generate_population_colors(
    populations: List[str],
    custom_colors: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Generate distinct colors for each population.
    
    Parameters
    ----------
    populations : List[str]
        List of population names.
    custom_colors : Dict[str, str], optional
        Custom color assignments for specific populations.
    
    Returns
    -------
    Dict[str, str]
        Dictionary mapping population name to hex color.
    
    Examples
    --------
    >>> colors = generate_population_colors(['PopA', 'PopB', 'PopC'])
    >>> print(colors)
    {'PopA': '#E41A1C', 'PopB': '#377EB8', 'PopC': '#4DAF4A'}
    """
    pop_colors = {}
    
    # Apply custom colors first
    if custom_colors:
        for pop, color in custom_colors.items():
            if pop in populations:
                pop_colors[pop] = color
    
    # Assign remaining populations
    color_idx = 0
    for pop in populations:
        if pop not in pop_colors:
            pop_colors[pop] = DISTINCT_COLORS[color_idx % len(DISTINCT_COLORS)]
            color_idx += 1
    
    return pop_colors


def get_colormap(
    matrix: np.ndarray,
    prefer_diverging: bool = True,
) -> str:
    """
    Auto-select appropriate colormap based on data range.
    
    Parameters
    ----------
    matrix : np.ndarray
        Data matrix.
    prefer_diverging : bool, default True
        Prefer diverging colormap for data with both positive and negative.
    
    Returns
    -------
    str
        Matplotlib colormap name.
    
    Notes
    -----
    Selection logic:
    - RdBu_r: Data has both negative and positive values
    - YlOrRd: Data is all non-negative
    - Blues_r: Data is all non-positive
    """
    min_val = np.nanmin(matrix)
    max_val = np.nanmax(matrix)
    
    if min_val < 0 and max_val > 0:
        # Both negative and positive - use diverging
        return 'RdBu_r'
    elif min_val >= 0:
        # All non-negative - use sequential warm
        return 'YlOrRd'
    else:
        # All non-positive - use sequential cool
        return 'Blues_r'


def hex_to_rgb(hex_color: str) -> tuple:
    """Convert hex color to RGB tuple."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb: tuple) -> str:
    """Convert RGB tuple to hex color."""
    return '#{:02x}{:02x}{:02x}'.format(*rgb)


def lighten_color(hex_color: str, factor: float = 0.3) -> str:
    """
    Lighten a color by a factor.
    
    Parameters
    ----------
    hex_color : str
        Hex color string.
    factor : float, default 0.3
        Lightening factor (0-1).
    
    Returns
    -------
    str
        Lightened hex color.
    """
    rgb = hex_to_rgb(hex_color)
    lightened = tuple(int(c + (255 - c) * factor) for c in rgb)
    return rgb_to_hex(lightened)


def darken_color(hex_color: str, factor: float = 0.3) -> str:
    """
    Darken a color by a factor.
    
    Parameters
    ----------
    hex_color : str
        Hex color string.
    factor : float, default 0.3
        Darkening factor (0-1).
    
    Returns
    -------
    str
        Darkened hex color.
    """
    rgb = hex_to_rgb(hex_color)
    darkened = tuple(int(c * (1 - factor)) for c in rgb)
    return rgb_to_hex(darkened)


# Edge color gradient for network visualization
# Based on KING kinship relationship degrees:
# - 3rd degree: 0.0442-0.0884 (first cousins)
# - 2nd degree: 0.0884-0.177 (half siblings, grandparent-grandchild)
# - 1st degree: 0.177-0.354 (parent-offspring, full siblings)
# - MZ twin/duplicate: ≥0.354
EDGE_COLOR_GRADIENT = {
    1: '#fee5d9',  # Lightest - 3rd degree (0.0442-0.0884)
    2: '#fcae91',  # 2nd degree (0.0884-0.177)
    3: '#fb6a4a',  # 1st degree (0.177-0.354)
    4: '#cb181d',  # Darkest - MZ twin/duplicate (≥0.354)
}

# KING kinship thresholds for relationship degree
KING_EDGE_THRESHOLDS = (0.0884, 0.177, 0.354)


def get_edge_color(
    value: float,
    thresholds: tuple = None,
) -> tuple:
    """
    Get edge color based on KING kinship value.
    
    Uses biologically meaningful thresholds based on KING relationship degrees:
    - < 0.0884: 3rd degree (first cousins)
    - 0.0884-0.177: 2nd degree (half siblings, grandparent-grandchild, avuncular)
    - 0.177-0.354: 1st degree (parent-offspring, full siblings)
    - ≥ 0.354: MZ twin / duplicate
    
    Parameters
    ----------
    value : float
        KING kinship coefficient.
    thresholds : tuple, optional
        Custom thresholds. Default uses KING relationship thresholds (0.0884, 0.177, 0.354).
    
    Returns
    -------
    tuple
        (color_hex, category_label)
    """
    if thresholds is None:
        thresholds = KING_EDGE_THRESHOLDS
    
    t1, t2, t3 = thresholds
    
    if value < t1:
        return EDGE_COLOR_GRADIENT[1], "3rd degree"
    elif value < t2:
        return EDGE_COLOR_GRADIENT[2], "2nd degree"
    elif value < t3:
        return EDGE_COLOR_GRADIENT[3], "1st degree"
    else:
        return EDGE_COLOR_GRADIENT[4], "MZ twin"
