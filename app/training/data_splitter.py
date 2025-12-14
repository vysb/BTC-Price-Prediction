"""Data splitting with random deviation for train/test split."""

import pandas as pd
import numpy as np
from typing import Tuple, Optional


def split_data_with_random_deviation(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    deviation: float = 0.1,
    random_state: Optional[int] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """Split data into train and test sets with random deviation.
    
    Args:
        df: DataFrame sorted by time
        train_ratio: Base ratio for training data (default: 0.7 = 70%)
        deviation: Maximum deviation from base ratio (default: 0.1 = ±10%)
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (train_df, test_df, split_index)
        - train_df: Training data (older data, left side)
        - test_df: Test data (newer data, right side)
        - split_index: Index where split occurred
    """
    if len(df) == 0:
        raise ValueError("DataFrame is empty")
    
    if not (0 < train_ratio < 1):
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")
    
    if not (0 <= deviation <= 1):
        raise ValueError(f"deviation must be between 0 and 1, got {deviation}")
    
    # Ensure data is sorted by time
    df = df.sort_values("time").reset_index(drop=True)
    
    total_len = len(df)
    
    # Calculate base split point
    base_split_idx = int(total_len * train_ratio)
    
    # Calculate maximum deviation in number of samples
    max_deviation_samples = int(total_len * deviation)
    
    # Generate random deviation
    if random_state is not None:
        np.random.seed(random_state)
    
    # Random deviation from -max_deviation_samples to +max_deviation_samples
    random_deviation = np.random.randint(-max_deviation_samples, max_deviation_samples + 1)
    
    # Apply deviation to split index
    split_idx = base_split_idx + random_deviation
    
    # Ensure split index is within valid range
    # Need at least 1 sample in train and test
    split_idx = max(1, min(split_idx, total_len - 1))
    
    # Split data
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    # Calculate actual ratios
    actual_train_ratio = len(train_df) / total_len
    actual_test_ratio = len(test_df) / total_len
    
    print(f"Data split:")
    print(f"  Total samples: {total_len}")
    print(f"  Base train ratio: {train_ratio:.1%}")
    print(f"  Random deviation: {random_deviation} samples ({random_deviation/total_len:.1%})")
    print(f"  Actual train ratio: {actual_train_ratio:.1%} ({len(train_df)} samples)")
    print(f"  Actual test ratio: {actual_test_ratio:.1%} ({len(test_df)} samples)")
    print(f"  Split index: {split_idx}")
    
    return train_df, test_df, split_idx
