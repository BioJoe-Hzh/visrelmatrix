"""
Hybrid detection module for VisRelMatrix.

Detects cross-population related pairs indicating recent hybridization events.
Uses KING kinship thresholds for relationship degree inference.
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .matrix import RelationshipMatrix

logger = logging.getLogger(__name__)


# KING kinship thresholds for relationship degree inference
# Reference: Manichaikul et al. 2010, Bioinformatics
KING_THRESHOLDS = {
    'MZ_twin': (0.354, float('inf')),      # Monozygotic twins / duplicates
    '1st_degree': (0.177, 0.354),           # Parent-offspring, full siblings
    '2nd_degree': (0.0884, 0.177),          # Half siblings, grandparent-grandchild, avuncular
    '3rd_degree': (0.0442, 0.0884),         # First cousins
}


@dataclass
class HybridPair:
    """Represents a detected hybrid pair."""
    sample1: str
    sample2: str
    pop1: str
    pop2: str
    kinship: float
    relationship: str
    
    def __str__(self) -> str:
        return f"{self.sample1} ({self.pop1}) - {self.sample2} ({self.pop2}): {self.kinship:.4f} ({self.relationship})"


def get_relationship_degree(kinship: float) -> Optional[str]:
    """
    Infer relationship degree from KING kinship coefficient.
    
    Parameters
    ----------
    kinship : float
        KING kinship coefficient.
    
    Returns
    -------
    str or None
        Relationship degree name, or None if unrelated.
    """
    for degree, (lower, upper) in KING_THRESHOLDS.items():
        if lower <= kinship < upper:
            return degree
    return None


def detect_hybrids(
    rm: RelationshipMatrix,
    min_degree: str = '2nd_degree',
    max_degree: str = '1st_degree',
    exclude_same_pop: bool = True,
) -> List[HybridPair]:
    """
    Detect cross-population related pairs (potential hybrids).
    
    This function identifies sample pairs from different populations
    that have kinship coefficients indicating close relationships,
    which may indicate recent hybridization events.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        Relationship matrix with population information.
    min_degree : str
        Minimum relationship degree to include.
        Options: 'MZ_twin', '1st_degree', '2nd_degree', '3rd_degree'
        Default: '2nd_degree'
    max_degree : str
        Maximum relationship degree to include.
        Options: 'MZ_twin', '1st_degree', '2nd_degree', '3rd_degree'
        Default: '1st_degree' (includes MZ_twin and 1st_degree)
    exclude_same_pop : bool
        If True, only report pairs from different populations.
        Default: True
    
    Returns
    -------
    List[HybridPair]
        List of detected hybrid pairs, sorted by kinship (descending).
    
    Raises
    ------
    ValueError
        If population information is not loaded.
    """
    if rm.sample_to_pop is None:
        raise ValueError("Population information is required. Load with load_population().")
    
    # Get threshold range
    degree_order = ['3rd_degree', '2nd_degree', '1st_degree', 'MZ_twin']
    
    min_idx = degree_order.index(min_degree)
    max_idx = degree_order.index(max_degree)
    
    # Get the kinship range
    min_threshold = KING_THRESHOLDS[min_degree][0]
    max_threshold = KING_THRESHOLDS[max_degree][1]
    
    logger.info(f"Detecting hybrids with kinship in [{min_threshold:.4f}, {max_threshold})")
    logger.info(f"Relationship degrees: {degree_order[min_idx:max_idx+1]}")
    
    hybrids = []
    matrix = rm.matrix
    sample_ids = rm.sample_ids
    n = len(sample_ids)
    
    # Iterate through upper triangle of matrix
    for i in range(n):
        for j in range(i + 1, n):
            kinship = matrix[i, j]
            
            # Check if kinship is in the target range
            if kinship < min_threshold:
                continue
            if max_threshold != float('inf') and kinship >= max_threshold:
                continue
            
            sample1 = sample_ids[i]
            sample2 = sample_ids[j]
            pop1 = rm.get_population(sample1)
            pop2 = rm.get_population(sample2)
            
            # Skip if same population and exclude_same_pop is True
            if exclude_same_pop and pop1 == pop2:
                continue
            
            # Determine relationship degree
            relationship = get_relationship_degree(kinship)
            
            if relationship is None:
                continue
            
            hybrids.append(HybridPair(
                sample1=sample1,
                sample2=sample2,
                pop1=pop1 or "Unknown",
                pop2=pop2 or "Unknown",
                kinship=kinship,
                relationship=relationship,
            ))
    
    # Sort by kinship (descending)
    hybrids.sort(key=lambda x: x.kinship, reverse=True)
    
    logger.info(f"Found {len(hybrids)} cross-population related pairs")
    
    return hybrids


def save_hybrids(
    hybrids: List[HybridPair],
    output: str,
    format: str = 'tsv',
) -> None:
    """
    Save detected hybrid pairs to file.
    
    Parameters
    ----------
    hybrids : List[HybridPair]
        List of hybrid pairs.
    output : str
        Output file path.
    format : str
        Output format: 'tsv' or 'csv'.
    """
    sep = '\t' if format == 'tsv' else ','
    
    with open(output, 'w') as f:
        # Header
        f.write(f"Sample1{sep}Population1{sep}Sample2{sep}Population2{sep}Kinship{sep}Relationship\n")
        
        for pair in hybrids:
            f.write(f"{pair.sample1}{sep}{pair.pop1}{sep}{pair.sample2}{sep}{pair.pop2}{sep}{pair.kinship:.6f}{sep}{pair.relationship}\n")
    
    logger.info(f"Saved {len(hybrids)} hybrid pairs to: {output}")


def summarize_hybrids(hybrids: List[HybridPair]) -> pd.DataFrame:
    """
    Summarize hybrid pairs by population pair.
    
    Parameters
    ----------
    hybrids : List[HybridPair]
        List of hybrid pairs.
    
    Returns
    -------
    pd.DataFrame
        Summary table with counts per population pair.
    """
    if not hybrids:
        return pd.DataFrame(columns=['Pop1', 'Pop2', 'Count', 'Mean_Kinship', 'Max_Kinship'])
    
    # Create population pair keys (sorted to avoid duplicates)
    pop_pairs = {}
    for pair in hybrids:
        key = tuple(sorted([pair.pop1, pair.pop2]))
        if key not in pop_pairs:
            pop_pairs[key] = []
        pop_pairs[key].append(pair.kinship)
    
    # Build summary table
    rows = []
    for (pop1, pop2), kinships in sorted(pop_pairs.items()):
        rows.append({
            'Pop1': pop1,
            'Pop2': pop2,
            'Count': len(kinships),
            'Mean_Kinship': np.mean(kinships),
            'Max_Kinship': np.max(kinships),
        })
    
    return pd.DataFrame(rows)


def get_hybrid_samples(hybrids: List[HybridPair]) -> Dict[str, List[str]]:
    """
    Get unique samples involved in hybrid pairs, grouped by population.
    
    Parameters
    ----------
    hybrids : List[HybridPair]
        List of hybrid pairs.
    
    Returns
    -------
    Dict[str, List[str]]
        Dictionary mapping population to list of samples involved in hybrids.
    """
    samples_by_pop = {}
    
    for pair in hybrids:
        if pair.pop1 not in samples_by_pop:
            samples_by_pop[pair.pop1] = set()
        if pair.pop2 not in samples_by_pop:
            samples_by_pop[pair.pop2] = set()
        
        samples_by_pop[pair.pop1].add(pair.sample1)
        samples_by_pop[pair.pop2].add(pair.sample2)
    
    # Convert sets to sorted lists
    return {pop: sorted(samples) for pop, samples in sorted(samples_by_pop.items())}
