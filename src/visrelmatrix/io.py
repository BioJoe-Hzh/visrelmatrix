"""
Input/Output utilities for reading relationship matrices and metadata.

Supports PLINK2 KING square matrix format and population assignment files.
"""

import os
import logging
from typing import Tuple, Dict, List, Optional, Union
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Built-in presets for long-format pairwise files
PAIRWISE_PRESETS = {
    # PLINK2 KING .kin long format
    "king": {
        "id1_col": "ID1",
        "id2_col": "ID2",
        "value_expr": "Kinship",  # can be a column name or expression
        "diagonal_value": 0.5,
        "description": "PLINK2 KING .kin output using Kinship column",
    },
}


def _pairs_to_square_matrix(
    df: pd.DataFrame,
    id1_col: str,
    id2_col: str,
    value_series: pd.Series,
    diagonal_value: Optional[float] = 0.5,
) -> Tuple[np.ndarray, List[str]]:
    """
    Convert a long-format pairwise DataFrame to a square matrix.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long-format pairwise table.
    id1_col : str
        Column containing the first sample ID.
    id2_col : str
        Column containing the second sample ID.
    value_series : pd.Series
        Series of numeric values aligned with df rows.
    diagonal_value : float, optional
        Value to fill on the diagonal (self relationships).
    
    Returns
    -------
    Tuple[np.ndarray, List[str]]
        - Square matrix
        - Sorted list of sample IDs
    """
    # Extract unique IDs
    all_ids = set(df[id1_col].unique()) | set(df[id2_col].unique())
    sample_ids = sorted(list(all_ids))
    n_samples = len(sample_ids)
    
    logger.info(f"Found {n_samples} unique samples in pairwise table")
    
    id_to_idx = {sample_id: idx for idx, sample_id in enumerate(sample_ids)}
    
    # Initialize matrix with NaN for missing values
    matrix = np.full((n_samples, n_samples), np.nan, dtype=float)
    
    # Set diagonal
    if diagonal_value is not None:
        np.fill_diagonal(matrix, diagonal_value)
    
    # Fill matrix values
    for i, row in df.iterrows():
        v = value_series.iloc[i]
        id1 = row[id1_col]
        id2 = row[id2_col]
        
        if pd.isna(v):
            continue
        
        idx1 = id_to_idx[id1]
        idx2 = id_to_idx[id2]
        
        matrix[idx1, idx2] = v
        matrix[idx2, idx1] = v
    
    # Report missing pairs
    n_pairs = (n_samples * (n_samples - 1)) // 2
    n_missing = np.sum(np.isnan(np.triu(matrix, k=1)))
    
    if n_missing > 0:
        logger.warning(
            f"Matrix has {n_missing}/{n_pairs} missing pairwise values. "
            "These remain as NaN."
        )
    
    # Report value statistics
    values_clean = value_series.dropna()
    if len(values_clean) > 0:
        logger.info(
            f"Pairwise values range: [{values_clean.min():.4f}, {values_clean.max():.4f}], "
            f"mean: {values_clean.mean():.4f}"
        )
    
    return matrix, sample_ids


def read_square_matrix(
    matrix_file: Union[str, Path],
    delimiter: Optional[str] = None,
    skip_header: bool = True,
) -> np.ndarray:
    """
    Read a square distance/relationship matrix from file.
    
    Supports PLINK2 KING square matrix format and other delimited formats.
    Automatically detects headers starting with '#'.
    
    Parameters
    ----------
    matrix_file : str or Path
        Path to the square matrix file.
    delimiter : str, optional
        Field delimiter. If None, auto-detects (whitespace or tab).
    skip_header : bool, default True
        Whether to skip lines starting with '#'.
    
    Returns
    -------
    np.ndarray
        2D square matrix of shape (n_samples, n_samples).
    
    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If the matrix is not square or contains invalid values.
    
    Examples
    --------
    >>> matrix = read_square_matrix("prefix.prune.king")
    >>> print(matrix.shape)
    (100, 100)
    """
    matrix_file = Path(matrix_file)
    
    if not matrix_file.exists():
        raise FileNotFoundError(f"Matrix file not found: {matrix_file}")
    
    logger.info(f"Reading square matrix from: {matrix_file}")
    
    # Read file, handling potential headers
    lines = []
    with open(matrix_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Skip header lines starting with #
            if skip_header and line.startswith('#'):
                logger.debug(f"Skipping header line: {line[:50]}...")
                continue
            lines.append(line)
    
    if not lines:
        raise ValueError(f"No data found in matrix file: {matrix_file}")
    
    # Auto-detect delimiter
    if delimiter is None:
        first_line = lines[0]
        if '\t' in first_line:
            delimiter = '\t'
        else:
            delimiter = None  # Use whitespace splitting
    
    # Parse matrix
    matrix_data = []
    for i, line in enumerate(lines):
        if delimiter:
            values = line.split(delimiter)
        else:
            values = line.split()
        
        try:
            row = [float(v) for v in values]
            matrix_data.append(row)
        except ValueError as e:
            raise ValueError(f"Invalid numeric value at line {i+1}: {e}")
    
    matrix = np.array(matrix_data)
    
    # Validate square matrix
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols:
        raise ValueError(
            f"Matrix is not square: {n_rows} rows x {n_cols} columns. "
            "Expected a square matrix."
        )
    
    logger.info(f"Loaded {n_rows}x{n_cols} matrix")
    
    # Check for NaN/Inf values
    if np.any(np.isnan(matrix)):
        n_nan = np.sum(np.isnan(matrix))
        logger.warning(f"Matrix contains {n_nan} NaN values")
    
    if np.any(np.isinf(matrix)):
        n_inf = np.sum(np.isinf(matrix))
        logger.warning(f"Matrix contains {n_inf} Inf values")
    
    return matrix


def read_king_pairwise(
    kin_file: Union[str, Path],
    kinship_col: str = "Kinship",
    id1_col: str = "ID1",
    id2_col: str = "ID2",
    diagonal_value: float = 0.5,
) -> Tuple[np.ndarray, List[str]]:
    """
    Read KING pairwise output (.kin format) and convert to square matrix.
    
    KING outputs pairwise relationships in long format with columns:
    FID, ID1, ID2, N_SNP, Z0, Phi, HetHet, IBS0, Kinship, Error
    
    This function extracts the Kinship values and constructs a symmetric
    square matrix with diagonal values set to 0.5 (self-kinship).
    
    Parameters
    ----------
    kin_file : str or Path
        Path to KING .kin output file.
    kinship_col : str, default "Kinship"
        Name of the column containing kinship coefficients.
    id1_col : str, default "ID1"
        Name of the first sample ID column.
    id2_col : str, default "ID2"
        Name of the second sample ID column.
    
    Returns
    -------
    Tuple[np.ndarray, List[str]]
        - Square kinship matrix of shape (n_samples, n_samples)
        - Sorted list of sample IDs corresponding to matrix rows/columns
    
    Notes
    -----
    Use :func:`convert_pairwise_file` for a more general long-format converter
    that supports presets and custom formulas.
    
    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If required columns are missing or file is empty.
    
    Notes
    -----
    - The matrix is symmetric: matrix[i,j] == matrix[j,i]
    - Diagonal elements are set to 0.5 (expected kinship with self)
    - Missing pairs are filled with NaN
    
    Examples
    --------
    >>> matrix, sample_ids = read_king_pairwise("output.kin")
    >>> print(f"Loaded {len(sample_ids)} samples")
    >>> print(f"Matrix shape: {matrix.shape}")
    """
    kin_file = Path(kin_file)
    
    if not kin_file.exists():
        raise FileNotFoundError(f"KING .kin file not found: {kin_file}")
    
    logger.info(f"Reading KING pairwise kinship from: {kin_file}")
    
    # Read the file with pandas for easier column handling
    try:
        df = pd.read_csv(kin_file, sep='\t', engine='python')
    except Exception as e:
        raise ValueError(f"Failed to read KING .kin file: {e}")
    
    # Validate required columns
    required_cols = [id1_col, id2_col, kinship_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )
    
    if len(df) == 0:
        raise ValueError(f"KING .kin file is empty: {kin_file}")
    
    logger.info(f"Loaded {len(df)} pairwise relationships")
    
    # Build matrix
    matrix, sample_ids = _pairs_to_square_matrix(
        df,
        id1_col=id1_col,
        id2_col=id2_col,
        value_series=df[kinship_col],
        diagonal_value=diagonal_value,
    )
    
    return matrix, sample_ids


def convert_pairwise_file(
    pairwise_file: Union[str, Path],
    format_name: str = "king",
    id1_col: Optional[str] = None,
    id2_col: Optional[str] = None,
    value_col: Optional[str] = None,
    value_expr: Optional[str] = None,
    delimiter: Optional[str] = None,
    diagonal_value: Optional[float] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Convert a long-format pairwise table to a square matrix using presets or a custom formula.
    
    Parameters
    ----------
    pairwise_file : str or Path
        Input file containing long-format pairwise relationships.
    format_name : str, default "king"
        Built-in preset name. Currently supports:
        - "king": PLINK2 KING .kin with columns ID1, ID2, Kinship
    id1_col : str, optional
        Override for first sample ID column.
    id2_col : str, optional
        Override for second sample ID column.
    value_col : str, optional
        Column containing the pairwise value. Ignored if value_expr is provided.
    value_expr : str, optional
        Pandas expression to compute the pairwise value from columns.
        Examples: "Kinship", "Phi * 2", "1 - IBS0".
    delimiter : str, optional
        Field delimiter passed to pandas.read_csv (auto-detected if None).
    diagonal_value : float, optional
        Value to place on the diagonal. If None, diagonal is left as NaN.
    
    Returns
    -------
    Tuple[np.ndarray, List[str]]
        - Square matrix
        - Sorted list of sample IDs
    
    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If required columns are missing or expression fails.
    
    Examples
    --------
    >>> matrix, ids = convert_pairwise_file("output.kin", format_name="king")
    >>> matrix2, ids2 = convert_pairwise_file(
    ...     "custom.tsv",
    ...     format_name="custom",
    ...     id1_col="sampleA",
    ...     id2_col="sampleB",
    ...     value_expr="1 - distance",
    ... )
    """
    pairwise_file = Path(pairwise_file)
    
    if not pairwise_file.exists():
        raise FileNotFoundError(f"Pairwise file not found: {pairwise_file}")
    
    preset = PAIRWISE_PRESETS.get(format_name.lower(), None)
    
    if preset:
        logger.info(f"Using preset '{format_name.lower()}': {preset['description']}")
        id1_col = id1_col or preset["id1_col"]
        id2_col = id2_col or preset["id2_col"]
        if value_expr is None and value_col is None:
            value_expr = preset.get("value_expr")
        diagonal_value = diagonal_value if diagonal_value is not None else preset.get("diagonal_value", 0.0)
    else:
        logger.info("Using custom column/expression settings (no preset matched)")
        diagonal_value = diagonal_value if diagonal_value is not None else 0.0
    
    # Read file with auto delimiter if not provided
    read_kwargs = {'engine': 'python'}
    read_kwargs['sep'] = None if delimiter is None else delimiter
    
    try:
        df = pd.read_csv(pairwise_file, **read_kwargs)
    except Exception as e:
        raise ValueError(f"Failed to read pairwise file: {e}")
    
    # Validate ID columns
    if not id1_col or not id2_col:
        raise ValueError("id1_col and id2_col must be specified (either by preset or arguments)")
    for col in (id1_col, id2_col):
        if col not in df.columns:
            raise ValueError(f"Missing required ID column '{col}'. Available columns: {list(df.columns)}")
    
    # Determine value series
    if value_expr:
        try:
            values = pd.to_numeric(df.eval(value_expr), errors='coerce')
        except Exception as e:
            raise ValueError(f"Failed to evaluate value expression '{value_expr}': {e}")
    else:
        target_col = value_col or preset.get("value_expr") if preset else None
        if not target_col:
            raise ValueError("value_col or value_expr must be provided to extract pairwise values")
        if target_col not in df.columns:
            raise ValueError(f"Value column '{target_col}' not found. Available: {list(df.columns)}")
        values = pd.to_numeric(df[target_col], errors='coerce')
    
    matrix, sample_ids = _pairs_to_square_matrix(
        df,
        id1_col=id1_col,
        id2_col=id2_col,
        value_series=values,
        diagonal_value=diagonal_value,
    )
    
    return matrix, sample_ids


def read_sample_ids(
    id_file: Union[str, Path],
    skip_header: bool = True,
) -> List[str]:
    """
    Read sample IDs from a PLINK2 KING .id file.
    
    Handles files with optional '#IID' or '#FID IID' headers.
    
    Parameters
    ----------
    id_file : str or Path
        Path to the sample ID file (.king.id format).
    skip_header : bool, default True
        Whether to skip header lines starting with '#'.
    
    Returns
    -------
    List[str]
        List of sample IDs in order.
    
    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If no sample IDs are found.
    
    Examples
    --------
    >>> ids = read_sample_ids("prefix.prune.king.id")
    >>> print(len(ids))
    100
    """
    id_file = Path(id_file)
    
    if not id_file.exists():
        raise FileNotFoundError(f"ID file not found: {id_file}")
    
    logger.info(f"Reading sample IDs from: {id_file}")
    
    sample_ids = []
    header_skipped = False
    
    with open(id_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Handle header lines
            if line.startswith('#'):
                if skip_header:
                    logger.debug(f"Skipping header: {line}")
                    header_skipped = True
                    continue
                else:
                    # Remove # prefix but keep as data
                    line = line.lstrip('#')
            
            # Parse line - may have FID and IID columns
            parts = line.split()
            
            if len(parts) >= 2:
                # Assume format: FID IID or #FID IID
                # Use IID (second column) as sample ID
                # But check if first column looks like a header word
                if parts[0].upper() in ('FID', 'IID', '#FID', '#IID'):
                    if not header_skipped:
                        header_skipped = True
                        continue
                sample_id = parts[1] if len(parts) >= 2 else parts[0]
            else:
                # Single column - use as sample ID
                sample_id = parts[0]
            
            sample_ids.append(sample_id)
    
    if not sample_ids:
        raise ValueError(f"No sample IDs found in: {id_file}")
    
    logger.info(f"Loaded {len(sample_ids)} sample IDs")
    
    # Check for duplicates
    if len(sample_ids) != len(set(sample_ids)):
        duplicates = [x for x in sample_ids if sample_ids.count(x) > 1]
        unique_dups = list(set(duplicates))
        logger.warning(f"Found {len(unique_dups)} duplicate sample IDs: {unique_dups[:5]}...")
    
    return sample_ids


def read_population_file(
    pop_file: Union[str, Path],
    delimiter: str = '\t',
    has_header: bool = False,
    sample_col: int = 0,
    pop_col: int = 1,
) -> Tuple[Dict[str, str], List[str]]:
    """
    Read population assignment file.
    
    Parameters
    ----------
    pop_file : str or Path
        Path to population assignment file.
    delimiter : str, default '\\t'
        Field delimiter (tab by default).
    has_header : bool, default False
        Whether the file has a header line.
    sample_col : int, default 0
        Column index for sample IDs.
    pop_col : int, default 1
        Column index for population names.
    
    Returns
    -------
    Tuple[Dict[str, str], List[str]]
        - Dictionary mapping sample ID to population name
        - Sorted list of unique population names
    
    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If required columns are missing.
    
    Examples
    --------
    >>> sample_to_pop, populations = read_population_file("pop.txt")
    >>> print(f"Found {len(populations)} populations")
    Found 5 populations
    """
    pop_file = Path(pop_file)
    
    if not pop_file.exists():
        raise FileNotFoundError(f"Population file not found: {pop_file}")
    
    logger.info(f"Reading population file: {pop_file}")
    
    sample_to_pop = {}
    
    with open(pop_file, 'r') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            
            # Skip header
            if i == 0 and has_header:
                continue
            
            # Skip comment lines
            if line.startswith('#'):
                continue
            
            parts = line.split(delimiter)
            
            # Handle single-char delimiter that might be whitespace
            if len(parts) < 2 and delimiter == '\t':
                parts = line.split()
            
            if len(parts) <= max(sample_col, pop_col):
                logger.warning(f"Line {i+1} has insufficient columns: {line}")
                continue
            
            sample_id = parts[sample_col].strip()
            population = parts[pop_col].strip()
            
            if sample_id and population:
                sample_to_pop[sample_id] = population
    
    if not sample_to_pop:
        raise ValueError(f"No population assignments found in: {pop_file}")
    
    populations = sorted(list(set(sample_to_pop.values())))
    
    logger.info(f"Found {len(populations)} populations: {populations}")
    logger.info(f"Loaded population info for {len(sample_to_pop)} samples")
    
    return sample_to_pop, populations


def validate_matrix_ids(
    matrix: np.ndarray,
    sample_ids: List[str],
) -> None:
    """
    Validate that matrix dimensions match sample ID count.
    
    Parameters
    ----------
    matrix : np.ndarray
        Square matrix.
    sample_ids : List[str]
        List of sample IDs.
    
    Raises
    ------
    ValueError
        If dimensions don't match.
    """
    n_matrix = matrix.shape[0]
    n_ids = len(sample_ids)
    
    if n_matrix != n_ids:
        raise ValueError(
            f"Matrix dimension ({n_matrix}) doesn't match number of sample IDs ({n_ids}). "
            "Please ensure the matrix file and ID file correspond to the same samples."
        )
    
    logger.info(f"Validated: {n_matrix} samples in matrix, {n_ids} sample IDs")


def write_square_matrix(
    matrix: np.ndarray,
    output_file: Union[str, Path],
    sample_ids: Optional[List[str]] = None,
    delimiter: str = '\t',
    precision: int = 6,
) -> None:
    """
    Write a square matrix to file.
    
    Parameters
    ----------
    matrix : np.ndarray
        Square matrix to write.
    output_file : str or Path
        Output file path.
    sample_ids : List[str], optional
        Sample IDs to write as row/column headers.
    delimiter : str, default '\\t'
        Field delimiter.
    precision : int, default 6
        Number of decimal places.
    
    Examples
    --------
    >>> write_square_matrix(matrix, "output.king", sample_ids)
    """
    output_file = Path(output_file)
    
    logger.info(f"Writing matrix to: {output_file}")
    
    # Create DataFrame
    if sample_ids is not None:
        df = pd.DataFrame(matrix, index=sample_ids, columns=sample_ids)
    else:
        df = pd.DataFrame(matrix)
    
    # Write to file
    df.to_csv(output_file, sep=delimiter, float_format=f'%.{precision}f', header=False, index=False)
    
    logger.info(f"Wrote {matrix.shape[0]}x{matrix.shape[1]} matrix")


def write_sample_ids(
    sample_ids: List[str],
    output_file: Union[str, Path],
    write_header: bool = True,
) -> None:
    """
    Write sample IDs to file.
    
    Parameters
    ----------
    sample_ids : List[str]
        List of sample IDs.
    output_file : str or Path
        Output file path.
    write_header : bool, default True
        Whether to write '#IID' header.
    """
    output_file = Path(output_file)
    
    logger.info(f"Writing {len(sample_ids)} sample IDs to: {output_file}")
    
    with open(output_file, 'w') as f:
        if write_header:
            f.write("#IID\n")
        for sample_id in sample_ids:
            f.write(f"{sample_id}\n")
