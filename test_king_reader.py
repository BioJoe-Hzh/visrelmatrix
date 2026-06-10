#!/usr/bin/env python3
"""
Test script for reading KING pairwise format and converting to square matrix.
"""

import sys
from pathlib import Path

# Add src to path for local testing
sys.path.insert(0, str(Path(__file__).parent / "src"))

from visrelmatrix.io import read_king_pairwise, write_square_matrix, write_sample_ids
import numpy as np


def test_king_pairwise(kin_file: str, output_prefix: str = None):
    """Test reading KING .kin file and converting to square matrix."""
    
    print(f"Testing KING pairwise reader on: {kin_file}\n")
    
    # Read the KING pairwise file
    matrix, sample_ids = read_king_pairwise(kin_file)
    
    print(f"\nResults:")
    print(f"  Matrix shape: {matrix.shape}")
    print(f"  Number of samples: {len(sample_ids)}")
    print(f"  First 5 samples: {sample_ids[:5]}")
    print(f"  Last 5 samples: {sample_ids[-5:]}")
    
    # Check matrix properties
    print(f"\nMatrix properties:")
    print(f"  Diagonal (first 10): {np.diag(matrix)[:10]}")
    print(f"  Is symmetric: {np.allclose(matrix, matrix.T, equal_nan=True)}")
    
    # Statistics
    upper_tri = matrix[np.triu_indices_from(matrix, k=1)]
    upper_tri_clean = upper_tri[~np.isnan(upper_tri)]
    
    print(f"\nKinship statistics (excluding diagonal):")
    print(f"  Min: {upper_tri_clean.min():.6f}")
    print(f"  Max: {upper_tri_clean.max():.6f}")
    print(f"  Mean: {upper_tri_clean.mean():.6f}")
    print(f"  Median: {np.median(upper_tri_clean):.6f}")
    print(f"  Std: {upper_tri_clean.std():.6f}")
    
    # Count NaN values
    n_nan = np.sum(np.isnan(upper_tri))
    n_total = len(upper_tri)
    print(f"  Missing values: {n_nan}/{n_total} ({100*n_nan/n_total:.2f}%)")
    
    # Write outputs if requested
    if output_prefix:
        output_prefix = Path(output_prefix)
        
        matrix_file = output_prefix.with_suffix('.king')
        id_file = output_prefix.with_suffix('.king.id')
        
        print(f"\nWriting outputs:")
        write_square_matrix(matrix, matrix_file, delimiter='\t', precision=6)
        print(f"  Matrix: {matrix_file}")
        
        write_sample_ids(sample_ids, id_file)
        print(f"  Sample IDs: {id_file}")
    
    return matrix, sample_ids


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Test KING pairwise format reader"
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Input KING .kin file"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output prefix for square matrix and ID file"
    )
    
    args = parser.parse_args()
    
    test_king_pairwise(args.input, args.output)
