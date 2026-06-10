"""
Core data model for relationship/distance matrices.

Provides the RelationshipMatrix class that encapsulates the matrix data,
sample IDs, and population metadata with various transformation methods.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd

from .io import (
    read_square_matrix,
    read_sample_ids,
    read_population_file,
    validate_matrix_ids,
    write_square_matrix,
    write_sample_ids,
)

logger = logging.getLogger(__name__)


class RelationshipMatrix:
    """
    A class representing a pairwise relationship/distance matrix.
    
    This class encapsulates a square matrix along with sample IDs and optional
    population metadata. It provides methods for data transformation, filtering,
    and export.
    
    Attributes
    ----------
    matrix : np.ndarray
        The square relationship matrix.
    sample_ids : List[str]
        List of sample IDs corresponding to matrix rows/columns.
    sample_to_pop : Dict[str, str]
        Mapping of sample ID to population name (optional).
    populations : List[str]
        Sorted list of unique population names (optional).
    
    Examples
    --------
    >>> # Load from PLINK2 KING output
    >>> rm = RelationshipMatrix.from_plink2("prefix.king", "prefix.king.id")
    >>> rm.load_population("pop.txt")
    
    >>> # Apply transformations
    >>> rm.keep_positive()
    >>> rm.normalize(method='minmax', range=(0, 1))
    
    >>> # Access data
    >>> print(rm.shape)
    (100, 100)
    >>> print(rm.n_samples)
    100
    """
    
    def __init__(
        self,
        matrix: np.ndarray,
        sample_ids: List[str],
        sample_to_pop: Optional[Dict[str, str]] = None,
        populations: Optional[List[str]] = None,
    ):
        """
        Initialize a RelationshipMatrix.
        
        Parameters
        ----------
        matrix : np.ndarray
            Square relationship matrix.
        sample_ids : List[str]
            List of sample IDs in order.
        sample_to_pop : Dict[str, str], optional
            Mapping of sample ID to population.
        populations : List[str], optional
            Sorted list of unique populations.
        """
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"Matrix must be square, got shape {matrix.shape}")
        
        if len(sample_ids) != matrix.shape[0]:
            raise ValueError(
                f"Number of sample IDs ({len(sample_ids)}) must match "
                f"matrix dimension ({matrix.shape[0]})"
            )
        
        self._matrix = matrix.copy()
        self._sample_ids = list(sample_ids)
        self._sample_to_pop = dict(sample_to_pop) if sample_to_pop else None
        self._populations = list(populations) if populations else None
        
        # Create sample index mapping
        self._sample_to_idx = {s: i for i, s in enumerate(self._sample_ids)}
    
    # ==================== Class Methods (Constructors) ====================
    
    @classmethod
    def from_plink2(
        cls,
        matrix_file: Union[str, Path],
        id_file: Union[str, Path],
        population_file: Optional[Union[str, Path]] = None,
    ) -> "RelationshipMatrix":
        """
        Create RelationshipMatrix from PLINK2 KING output files.
        
        Parameters
        ----------
        matrix_file : str or Path
            Path to .king matrix file.
        id_file : str or Path
            Path to .king.id file.
        population_file : str or Path, optional
            Path to population assignment file.
        
        Returns
        -------
        RelationshipMatrix
            Initialized matrix object.
        
        Examples
        --------
        >>> rm = RelationshipMatrix.from_plink2(
        ...     "prefix.prune.king",
        ...     "prefix.prune.king.id",
        ...     "pop.txt"
        ... )
        """
        # Read matrix and IDs
        matrix = read_square_matrix(matrix_file)
        sample_ids = read_sample_ids(id_file)
        
        # Validate dimensions match
        validate_matrix_ids(matrix, sample_ids)
        
        # Create instance
        rm = cls(matrix, sample_ids)
        
        # Load population data if provided
        if population_file:
            rm.load_population(population_file)
        
        return rm
    
    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        population_file: Optional[Union[str, Path]] = None,
    ) -> "RelationshipMatrix":
        """
        Create RelationshipMatrix from a pandas DataFrame.
        
        Parameters
        ----------
        df : pd.DataFrame
            Square DataFrame with sample IDs as index and columns.
        population_file : str or Path, optional
            Path to population assignment file.
        
        Returns
        -------
        RelationshipMatrix
            Initialized matrix object.
        """
        if df.shape[0] != df.shape[1]:
            raise ValueError(f"DataFrame must be square, got shape {df.shape}")
        
        matrix = df.values
        sample_ids = list(df.index)
        
        rm = cls(matrix, sample_ids)
        
        if population_file:
            rm.load_population(population_file)
        
        return rm
    
    # ==================== Properties ====================
    
    @property
    def matrix(self) -> np.ndarray:
        """Return a copy of the matrix."""
        return self._matrix.copy()
    
    @property
    def sample_ids(self) -> List[str]:
        """Return a copy of sample IDs."""
        return list(self._sample_ids)
    
    @property
    def sample_to_pop(self) -> Optional[Dict[str, str]]:
        """Return a copy of sample-to-population mapping."""
        return dict(self._sample_to_pop) if self._sample_to_pop else None
    
    @property
    def populations(self) -> Optional[List[str]]:
        """Return a copy of population list."""
        return list(self._populations) if self._populations else None
    
    @property
    def n_samples(self) -> int:
        """Number of samples."""
        return len(self._sample_ids)
    
    @property
    def shape(self) -> Tuple[int, int]:
        """Matrix shape."""
        return self._matrix.shape
    
    @property
    def has_population(self) -> bool:
        """Whether population data is loaded."""
        return self._sample_to_pop is not None
    
    @property
    def value_range(self) -> Tuple[float, float]:
        """Return (min, max) of matrix values."""
        return float(np.nanmin(self._matrix)), float(np.nanmax(self._matrix))
    
    @property
    def has_negative(self) -> bool:
        """Whether matrix contains negative values."""
        return float(np.nanmin(self._matrix)) < 0
    
    @property
    def has_positive(self) -> bool:
        """Whether matrix contains positive values."""
        return float(np.nanmax(self._matrix)) > 0
    
    # ==================== Data Access Methods ====================
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert to pandas DataFrame.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with sample IDs as index and columns.
        """
        return pd.DataFrame(
            self._matrix,
            index=self._sample_ids,
            columns=self._sample_ids,
        )
    
    def get_pairwise_values(self, include_diagonal: bool = False) -> np.ndarray:
        """
        Get all pairwise values from upper triangle.
        
        Parameters
        ----------
        include_diagonal : bool, default False
            Whether to include diagonal values.
        
        Returns
        -------
        np.ndarray
            1D array of pairwise values.
        """
        k = 0 if include_diagonal else 1
        return self._matrix[np.triu_indices(self.n_samples, k=k)]
    
    def get_value(self, sample1: str, sample2: str) -> float:
        """
        Get relationship value between two samples.
        
        Parameters
        ----------
        sample1 : str
            First sample ID.
        sample2 : str
            Second sample ID.
        
        Returns
        -------
        float
            Relationship value.
        """
        idx1 = self._sample_to_idx.get(sample1)
        idx2 = self._sample_to_idx.get(sample2)
        
        if idx1 is None:
            raise KeyError(f"Sample not found: {sample1}")
        if idx2 is None:
            raise KeyError(f"Sample not found: {sample2}")
        
        return float(self._matrix[idx1, idx2])
    
    def get_population(self, sample: str) -> Optional[str]:
        """
        Get population for a sample.
        
        Parameters
        ----------
        sample : str
            Sample ID.
        
        Returns
        -------
        str or None
            Population name, or None if not found.
        """
        if self._sample_to_pop is None:
            return None
        return self._sample_to_pop.get(sample)
    
    def get_samples_by_population(self, population: str) -> List[str]:
        """
        Get all samples belonging to a population.
        
        Parameters
        ----------
        population : str
            Population name.
        
        Returns
        -------
        List[str]
            List of sample IDs in this population.
        """
        if self._sample_to_pop is None:
            return []
        
        return [s for s in self._sample_ids if self._sample_to_pop.get(s) == population]
    
    # ==================== Population Methods ====================
    
    def load_population(
        self,
        pop_file: Union[str, Path],
        delimiter: str = '\t',
    ) -> None:
        """
        Load population assignments from file.
        
        Parameters
        ----------
        pop_file : str or Path
            Path to population assignment file.
        delimiter : str, default '\\t'
            Field delimiter.
        """
        sample_to_pop, populations = read_population_file(pop_file, delimiter=delimiter)
        
        self._sample_to_pop = sample_to_pop
        self._populations = populations
        
        # Count matched samples
        matched = sum(1 for s in self._sample_ids if s in sample_to_pop)
        logger.info(f"Matched {matched}/{self.n_samples} samples with population data")
    
    def set_population(
        self,
        sample_to_pop: Dict[str, str],
    ) -> None:
        """
        Set population assignments from a dictionary.
        
        Parameters
        ----------
        sample_to_pop : Dict[str, str]
            Mapping of sample ID to population name.
        """
        self._sample_to_pop = dict(sample_to_pop)
        self._populations = sorted(list(set(sample_to_pop.values())))
        
        matched = sum(1 for s in self._sample_ids if s in sample_to_pop)
        logger.info(f"Set population for {matched}/{self.n_samples} samples")
    
    # ==================== Transformation Methods ====================
    
    def keep_positive(self, inplace: bool = True) -> Optional["RelationshipMatrix"]:
        """
        Keep only positive values, set negative values to 0.
        
        Parameters
        ----------
        inplace : bool, default True
            Whether to modify in place.
        
        Returns
        -------
        RelationshipMatrix or None
            Modified matrix if inplace=False, else None.
        """
        if inplace:
            self._matrix = np.maximum(self._matrix, 0)
            logger.info("Converted negative values to 0")
            return None
        else:
            rm = self.copy()
            rm._matrix = np.maximum(rm._matrix, 0)
            return rm
    
    def normalize_king(self, inplace: bool = True) -> Optional["RelationshipMatrix"]:
        """
        Preprocess PLINK2 KING kinship matrix.
        
        KING kinship coefficients can have negative values for samples from
        different populations/species (indicating distant relationships).
        
        This method sets all negative values to 0, treating different 
        populations as unrelated. Positive values are kept as-is.
        
        Parameters
        ----------
        inplace : bool, default True
            Whether to modify in place.
        
        Returns
        -------
        RelationshipMatrix or None
            Modified matrix if inplace=False, else None.
        
        Examples
        --------
        >>> rm = RelationshipMatrix.from_plink2("data.king", "data.king.id")
        >>> rm.normalize_king()  # In-place modification
        >>> print(rm.value_range)  # Negative values now 0
        """
        if not inplace:
            rm = self.copy()
            rm.normalize_king(inplace=True)
            return rm
        
        # Get original range for logging
        orig_min, orig_max = self.value_range
        
        # Set negative values to 0, keep positive values as-is
        n_negative = np.sum(self._matrix < 0)
        self._matrix = np.maximum(self._matrix, 0)
        
        new_min, new_max = self.value_range
        
        logger.info(
            f"KING preprocessing: original range [{orig_min:.4f}, {orig_max:.4f}] -> "
            f"[{new_min:.4f}, {new_max:.4f}], {n_negative} negative values set to 0"
        )
        
        return None
    
    def keep_negative(self, inplace: bool = True) -> Optional["RelationshipMatrix"]:
        """
        Keep only negative values, set positive values to 0.
        
        Parameters
        ----------
        inplace : bool, default True
            Whether to modify in place.
        
        Returns
        -------
        RelationshipMatrix or None
            Modified matrix if inplace=False, else None.
        """
        if inplace:
            self._matrix = np.minimum(self._matrix, 0)
            logger.info("Converted positive values to 0")
            return None
        else:
            rm = self.copy()
            rm._matrix = np.minimum(rm._matrix, 0)
            return rm
    
    def normalize(
        self,
        method: str = 'minmax',
        target_range: Tuple[float, float] = (0, 1),
        inplace: bool = True,
    ) -> Optional["RelationshipMatrix"]:
        """
        Normalize matrix values.
        
        Parameters
        ----------
        method : str, default 'minmax'
            Normalization method:
            - 'minmax': Scale to target_range
            - 'symmetric': Scale to (-1, 1) with 0 preserved
            - 'zscore': Z-score normalization
        target_range : Tuple[float, float], default (0, 1)
            Target range for minmax normalization.
        inplace : bool, default True
            Whether to modify in place.
        
        Returns
        -------
        RelationshipMatrix or None
            Modified matrix if inplace=False, else None.
        """
        if not inplace:
            rm = self.copy()
            rm.normalize(method=method, target_range=target_range, inplace=True)
            return rm
        
        mat = self._matrix
        
        if method == 'minmax':
            min_val = np.nanmin(mat)
            max_val = np.nanmax(mat)
            
            if max_val - min_val == 0:
                logger.warning("Matrix has no variation, normalization skipped")
                return None
            
            # Scale to [0, 1] first
            normalized = (mat - min_val) / (max_val - min_val)
            
            # Scale to target range
            target_min, target_max = target_range
            self._matrix = normalized * (target_max - target_min) + target_min
            
            logger.info(f"Normalized to range {target_range}")
        
        elif method == 'symmetric':
            # Normalize to [-1, 1] preserving 0
            max_abs = max(abs(np.nanmin(mat)), abs(np.nanmax(mat)))
            
            if max_abs == 0:
                logger.warning("Matrix has no variation, normalization skipped")
                return None
            
            self._matrix = mat / max_abs
            logger.info("Normalized to symmetric range [-1, 1]")
        
        elif method == 'zscore':
            mean_val = np.nanmean(mat)
            std_val = np.nanstd(mat)
            
            if std_val == 0:
                logger.warning("Matrix has no variation, normalization skipped")
                return None
            
            self._matrix = (mat - mean_val) / std_val
            logger.info("Applied Z-score normalization")
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return None
    
    def clip(
        self,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        inplace: bool = True,
    ) -> Optional["RelationshipMatrix"]:
        """
        Clip matrix values to a range.
        
        Parameters
        ----------
        min_val : float, optional
            Minimum value (values below are set to this).
        max_val : float, optional
            Maximum value (values above are set to this).
        inplace : bool, default True
            Whether to modify in place.
        
        Returns
        -------
        RelationshipMatrix or None
            Modified matrix if inplace=False, else None.
        """
        if inplace:
            self._matrix = np.clip(self._matrix, min_val, max_val)
            logger.info(f"Clipped values to [{min_val}, {max_val}]")
            return None
        else:
            rm = self.copy()
            rm._matrix = np.clip(rm._matrix, min_val, max_val)
            return rm
    
    # ==================== Subsetting Methods ====================
    
    def subset(
        self,
        samples: List[str],
        inplace: bool = False,
    ) -> Optional["RelationshipMatrix"]:
        """
        Subset matrix to specified samples.
        
        Parameters
        ----------
        samples : List[str]
            List of sample IDs to keep.
        inplace : bool, default False
            Whether to modify in place.
        
        Returns
        -------
        RelationshipMatrix or None
            Subsetted matrix if inplace=False, else None.
        """
        # Validate samples
        missing = [s for s in samples if s not in self._sample_to_idx]
        if missing:
            raise KeyError(f"Samples not found: {missing[:5]}...")
        
        # Get indices
        indices = [self._sample_to_idx[s] for s in samples]
        
        # Subset matrix
        new_matrix = self._matrix[np.ix_(indices, indices)]
        new_ids = [self._sample_ids[i] for i in indices]
        
        # Subset population data
        new_sample_to_pop = None
        new_populations = None
        if self._sample_to_pop:
            new_sample_to_pop = {s: self._sample_to_pop[s] 
                                 for s in new_ids if s in self._sample_to_pop}
            new_populations = sorted(list(set(new_sample_to_pop.values())))
        
        if inplace:
            self._matrix = new_matrix
            self._sample_ids = new_ids
            self._sample_to_idx = {s: i for i, s in enumerate(new_ids)}
            self._sample_to_pop = new_sample_to_pop
            self._populations = new_populations
            logger.info(f"Subsetted to {len(new_ids)} samples")
            return None
        else:
            return RelationshipMatrix(
                new_matrix,
                new_ids,
                new_sample_to_pop,
                new_populations,
            )
    
    def remove_samples(
        self,
        samples: List[str],
        inplace: bool = False,
    ) -> Optional["RelationshipMatrix"]:
        """
        Remove specified samples from matrix.
        
        Parameters
        ----------
        samples : List[str]
            List of sample IDs to remove.
        inplace : bool, default False
            Whether to modify in place.
        
        Returns
        -------
        RelationshipMatrix or None
            Modified matrix if inplace=False, else None.
        """
        samples_to_remove = set(samples)
        remaining = [s for s in self._sample_ids if s not in samples_to_remove]
        
        if not remaining:
            raise ValueError("Cannot remove all samples")
        
        return self.subset(remaining, inplace=inplace)
    
    # ==================== I/O Methods ====================
    
    def save(
        self,
        matrix_file: Union[str, Path],
        id_file: Optional[Union[str, Path]] = None,
        delimiter: str = '\t',
        precision: int = 6,
    ) -> None:
        """
        Save matrix and sample IDs to files.
        
        Parameters
        ----------
        matrix_file : str or Path
            Output path for matrix.
        id_file : str or Path, optional
            Output path for sample IDs. If None, uses matrix_file + '.id'.
        delimiter : str, default '\\t'
            Field delimiter for matrix.
        precision : int, default 6
            Number of decimal places.
        """
        matrix_file = Path(matrix_file)
        
        if id_file is None:
            id_file = matrix_file.with_suffix(matrix_file.suffix + '.id')
        
        write_square_matrix(self._matrix, matrix_file, delimiter=delimiter, precision=precision)
        write_sample_ids(self._sample_ids, id_file)
        
        logger.info(f"Saved matrix to {matrix_file} and IDs to {id_file}")
    
    # ==================== Utility Methods ====================
    
    def copy(self) -> "RelationshipMatrix":
        """
        Create a deep copy of this matrix.
        
        Returns
        -------
        RelationshipMatrix
            Deep copy.
        """
        return RelationshipMatrix(
            self._matrix.copy(),
            list(self._sample_ids),
            dict(self._sample_to_pop) if self._sample_to_pop else None,
            list(self._populations) if self._populations else None,
        )
    
    def summary(self) -> Dict:
        """
        Get summary statistics.
        
        Returns
        -------
        Dict
            Summary statistics including n_samples, value_range, etc.
        """
        pairwise = self.get_pairwise_values()
        
        stats = {
            'n_samples': self.n_samples,
            'n_pairs': len(pairwise),
            'min': float(np.nanmin(pairwise)),
            'max': float(np.nanmax(pairwise)),
            'mean': float(np.nanmean(pairwise)),
            'median': float(np.nanmedian(pairwise)),
            'std': float(np.nanstd(pairwise)),
            'has_negative': self.has_negative,
            'has_positive': self.has_positive,
            'n_populations': len(self._populations) if self._populations else 0,
        }
        
        return stats
    
    def __repr__(self) -> str:
        """String representation."""
        pop_info = f", {len(self._populations)} populations" if self._populations else ""
        return f"RelationshipMatrix({self.n_samples} samples{pop_info})"
    
    def __len__(self) -> int:
        """Return number of samples."""
        return self.n_samples
