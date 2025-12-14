"""Labeling strategy for test data using local extrema."""

import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from typing import Optional

from app.training.volatility_threshold import calculate_adaptive_threshold


def find_local_minima(
    prices: pd.Series,
    threshold: pd.Series,
    window: int = 5,
    min_distance: int = 3
) -> np.ndarray:
    """Find local minima in price series.
    
    Args:
        prices: Price series
        threshold: Adaptive threshold series for filtering
        window: Window size for local extrema detection
        min_distance: Minimum distance between peaks
    
    Returns:
        Array of indices where local minima occur
    """
    # Invert prices to find minima using find_peaks
    inverted_prices = -prices.values
    
    # Use threshold to determine prominence
    # Convert threshold (percentage) to absolute value
    prominence = prices.values * threshold.values
    
    # Find peaks in inverted data (which are minima in original)
    peaks, properties = find_peaks(
        inverted_prices,
        distance=min_distance,
        prominence=prominence,
        width=window
    )
    
    return peaks


def find_local_maxima(
    prices: pd.Series,
    threshold: pd.Series,
    window: int = 5,
    min_distance: int = 3
) -> np.ndarray:
    """Find local maxima in price series.
    
    Args:
        prices: Price series
        threshold: Adaptive threshold series for filtering
        window: Window size for local extrema detection
        min_distance: Minimum distance between peaks
    
    Returns:
        Array of indices where local maxima occur
    """
    # Find peaks directly
    prominence = prices.values * threshold.values
    
    peaks, properties = find_peaks(
        prices.values,
        distance=min_distance,
        prominence=prominence,
        width=window
    )
    
    return peaks


def create_buy_sell_pairs(
    df: pd.DataFrame,
    buy_indices: np.ndarray,
    sell_indices: np.ndarray,
    price_col: str = "close",
    fees: float = 0.001
) -> pd.DataFrame:
    """Create buy-sell pairs with guaranteed profit.
    
    Args:
        df: DataFrame with price data
        buy_indices: Indices of buy signals (local minima)
        sell_indices: Indices of sell signals (local maxima)
        price_col: Column name for price
        fees: Trading fees
    
    Returns:
        DataFrame with buy_signal, sell_signal, expected_profit columns
    """
    result = pd.DataFrame(index=df.index)
    result["buy_signal"] = 0
    result["sell_signal"] = 0
    result["expected_profit"] = 0.0
    result["buy_price"] = 0.0
    result["sell_price"] = 0.0
    
    # Mark buy signals
    result.loc[buy_indices, "buy_signal"] = 1
    result.loc[buy_indices, "buy_price"] = df.loc[buy_indices, price_col]
    
    # Mark sell signals
    result.loc[sell_indices, "sell_signal"] = 1
    result.loc[sell_indices, "sell_price"] = df.loc[sell_indices, price_col]
    
    # Create profitable pairs
    # For each buy signal, find the next sell signal that gives profit
    for buy_idx in buy_indices:
        buy_price = df.iloc[buy_idx][price_col]
        
        # Find sell signals after this buy
        future_sells = sell_indices[sell_indices > buy_idx]
        
        if len(future_sells) > 0:
            # Find the first profitable sell
            for sell_idx in future_sells:
                sell_price = df.iloc[sell_idx][price_col]
                
                # Calculate profit
                profit = (sell_price - buy_price) / buy_price - 2 * fees
                
                if profit > 0:
                    # Mark this pair
                    result.loc[buy_idx, "expected_profit"] = profit
                    result.loc[sell_idx, "expected_profit"] = profit
                    break
    
    return result


def label_test_data_with_extrema(
    df: pd.DataFrame,
    price_col: str = "close",
    volatility_window: int = 30,
    volatility_multiplier: float = 1.5,
    base_threshold: float = 0.01,
    extrema_window: int = 5,
    min_distance: int = 3,
    fees: float = 0.001,
    min_profit_ratio: float = 0.01
) -> pd.DataFrame:
    """Label test data with buy/sell signals at local extrema.
    
    Args:
        df: Test DataFrame (must be sorted by time)
        price_col: Column name for price
        volatility_window: Window for volatility calculation
        volatility_multiplier: Multiplier for adaptive threshold
        base_threshold: Base threshold for extrema detection
        extrema_window: Window size for local extrema
        min_distance: Minimum distance between extrema
        fees: Trading fees
        min_profit_ratio: Minimum profit ratio for pairs
    
    Returns:
        DataFrame with added columns:
        - buy_signal: 1 if buy signal, 0 otherwise
        - sell_signal: 1 if sell signal, 0 otherwise
        - expected_profit: Expected profit for the pair
        - buy_price: Price at buy signal
        - sell_price: Price at sell signal
    """
    if len(df) == 0:
        raise ValueError("DataFrame is empty")
    
    # Ensure sorted by time
    df = df.sort_values("time").reset_index(drop=True)
    
    # Get price series
    prices = df[price_col]
    
    # Calculate adaptive threshold
    threshold = calculate_adaptive_threshold(
        prices,
        base_threshold=base_threshold,
        volatility_window=volatility_window,
        volatility_multiplier=volatility_multiplier,
        fees=fees
    )
    
    # Find local minima (buy signals)
    buy_indices = find_local_minima(
        prices,
        threshold,
        window=extrema_window,
        min_distance=min_distance
    )
    
    # Find local maxima (sell signals)
    sell_indices = find_local_maxima(
        prices,
        threshold,
        window=extrema_window,
        min_distance=min_distance
    )
    
    print(f"Found {len(buy_indices)} buy signals (local minima)")
    print(f"Found {len(sell_indices)} sell signals (local maxima)")
    
    # Create buy-sell pairs
    labeled_df = df.copy()
    pairs_df = create_buy_sell_pairs(
        labeled_df,
        buy_indices,
        sell_indices,
        price_col=price_col,
        fees=fees
    )
    
    # Add labels to DataFrame
    labeled_df["buy_signal"] = pairs_df["buy_signal"]
    labeled_df["sell_signal"] = pairs_df["sell_signal"]
    labeled_df["expected_profit"] = pairs_df["expected_profit"]
    labeled_df["buy_price"] = pairs_df["buy_price"]
    labeled_df["sell_price"] = pairs_df["sell_price"]
    
    # Filter pairs by minimum profit
    profitable_pairs = labeled_df[
        (labeled_df["buy_signal"] == 1) & (labeled_df["expected_profit"] >= min_profit_ratio)
    ]
    
    print(f"Created {len(profitable_pairs)} profitable buy-sell pairs")
    if len(profitable_pairs) > 0:
        avg_profit = profitable_pairs["expected_profit"].mean()
        print(f"Average expected profit: {avg_profit:.2%}")
    
    return labeled_df
