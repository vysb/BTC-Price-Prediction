"""Adaptive volatility-based threshold calculation."""

import pandas as pd
import numpy as np
from typing import Optional


def calculate_volatility(
    prices: pd.Series,
    window: int = 30,
    method: str = "std"
) -> pd.Series:
    """Calculate volatility of prices.
    
    Args:
        prices: Price series
        window: Rolling window size
        method: Method to calculate volatility ('std' or 'atr')
    
    Returns:
        Series with volatility values
    """
    if method == "std":
        returns = prices.pct_change()
        volatility = returns.rolling(window=window).std()
    elif method == "atr":
        # Average True Range approximation
        high = prices.rolling(window=window).max()
        low = prices.rolling(window=window).min()
        tr = high - low
        volatility = tr.rolling(window=window).mean() / prices
    else:
        raise ValueError(f"Unknown method: {method}. Use 'std' or 'atr'")
    
    return volatility.fillna(0)


def calculate_adaptive_threshold(
    prices: pd.Series,
    base_threshold: float = 0.01,
    volatility_window: int = 30,
    volatility_multiplier: float = 1.5,
    min_threshold: float = 0.005,
    max_threshold: float = 0.1,
    fees: float = 0.001,
    method: str = "std"
) -> pd.Series:
    """Calculate adaptive threshold based on volatility.
    
    Args:
        prices: Price series
        base_threshold: Base threshold value (default: 0.01 = 1%)
        volatility_window: Window for volatility calculation
        volatility_multiplier: Multiplier for volatility adjustment
        min_threshold: Minimum threshold value
        max_threshold: Maximum threshold value
        fees: Trading fees (default: 0.001 = 0.1%)
        method: Volatility calculation method ('std' or 'atr')
    
    Returns:
        Series with adaptive threshold values
    """
    # Calculate volatility
    volatility = calculate_volatility(prices, window=volatility_window, method=method)
    
    # Normalize volatility (relative to mean)
    mean_volatility = volatility.mean()
    if mean_volatility > 0:
        normalized_volatility = volatility / mean_volatility
    else:
        normalized_volatility = pd.Series(1.0, index=volatility.index)
    
    # Calculate adaptive threshold
    # threshold = base_threshold * (1 + volatility_multiplier * normalized_volatility)
    threshold = base_threshold * (1 + volatility_multiplier * normalized_volatility)
    
    # Add fees to ensure profitable trades
    threshold = threshold + 2 * fees
    
    # Clip to min/max bounds
    threshold = threshold.clip(lower=min_threshold, upper=max_threshold)
    
    return threshold


def get_threshold_at_index(
    threshold_series: pd.Series,
    index: int
) -> float:
    """Get threshold value at specific index.
    
    Args:
        threshold_series: Series with threshold values
        index: Index to get threshold for
    
    Returns:
        Threshold value at index
    """
    if index < 0 or index >= len(threshold_series):
        return threshold_series.iloc[-1] if len(threshold_series) > 0 else 0.01
    
    return threshold_series.iloc[index]
