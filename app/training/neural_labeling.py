"""Labeling strategy for neural network training with guaranteed profitability."""

import pandas as pd
import numpy as np
from typing import Optional, Tuple


def label_with_guaranteed_profit(
    df: pd.DataFrame,
    price_col: str = "close",
    horizon: int = 24,
    min_profit_threshold: float = 0.015,
    fees: float = 0.001
) -> pd.DataFrame:
    """Label data with guaranteed profitable buy/sell signals.
    
    This function creates labels where:
    - Buy signals: moments where price at t+horizon is guaranteed to be > price at t + fees + min_profit
    - Sell signals: moments where price at t+horizon is guaranteed to be < price at t - fees - min_profit
    - Hold: all other cases
    
    Args:
        df: DataFrame with price data (must be sorted by time)
        price_col: Column name for price
        horizon: Prediction horizon in hours
        min_profit_threshold: Minimum profit threshold (as fraction, e.g., 0.015 = 1.5%)
        fees: Trading fee rate (as fraction, e.g., 0.001 = 0.1%)
        
    Returns:
        DataFrame with added columns:
        - direction: 'buy', 'sell', or 'hold'
        - direction_idx: 0 for 'buy', 1 for 'sell', 2 for 'hold'
        - is_profitable_buy: 1 if buy would be profitable, 0 otherwise
        - is_profitable_sell: 1 if sell would be profitable, 0 otherwise
        - expected_profit_buy: Expected profit for buy action
        - expected_profit_sell: Expected profit for sell action
    """
    df = df.copy()
    df = df.sort_values("time").reset_index(drop=True)
    
    if len(df) < horizon + 1:
        raise ValueError(f"DataFrame must have at least {horizon + 1} rows")
    
    # Calculate future price
    df["future_price"] = df[price_col].shift(-horizon)
    
    # Calculate returns
    df["future_return"] = (df["future_price"] - df[price_col]) / df[price_col]
    
    # Calculate required return for profitable buy (after fees)
    required_return_buy = min_profit_threshold + 2 * fees
    
    # Calculate required return for profitable sell (after fees)
    # For sell, we need price to drop
    required_return_sell = -(min_profit_threshold + 2 * fees)
    
    # Initialize labels
    df["direction"] = "hold"
    df["direction_idx"] = 2
    df["is_profitable_buy"] = 0
    df["is_profitable_sell"] = 0
    df["expected_profit_buy"] = 0.0
    df["expected_profit_sell"] = 0.0
    
    # Label buy signals (price goes up enough)
    buy_mask = df["future_return"] >= required_return_buy
    df.loc[buy_mask, "direction"] = "buy"
    df.loc[buy_mask, "direction_idx"] = 0
    df.loc[buy_mask, "is_profitable_buy"] = 1
    df.loc[buy_mask, "expected_profit_buy"] = df.loc[buy_mask, "future_return"] - 2 * fees
    
    # Label sell signals (price goes down enough)
    sell_mask = df["future_return"] <= required_return_sell
    df.loc[sell_mask, "direction"] = "sell"
    df.loc[sell_mask, "direction_idx"] = 1
    df.loc[sell_mask, "is_profitable_sell"] = 1
    df.loc[sell_mask, "expected_profit_sell"] = -(df.loc[sell_mask, "future_return"]) - 2 * fees
    
    # Handle cases where both buy and sell could be profitable
    # (very volatile movements) - prioritize the more profitable one
    both_mask = buy_mask & sell_mask
    if both_mask.any():
        buy_profit = df.loc[both_mask, "expected_profit_buy"]
        sell_profit = df.loc[both_mask, "expected_profit_sell"]
        
        # Choose the more profitable action
        better_buy = buy_profit > sell_profit
        better_sell = ~better_buy
        
        df.loc[both_mask & better_buy, "direction"] = "buy"
        df.loc[both_mask & better_buy, "direction_idx"] = 0
        df.loc[both_mask & better_buy, "is_profitable_sell"] = 0
        
        df.loc[both_mask & better_sell, "direction"] = "sell"
        df.loc[both_mask & better_sell, "direction_idx"] = 1
        df.loc[both_mask & better_sell, "is_profitable_buy"] = 0
    
    # Fill NaN values (for last horizon rows where future_price is not available)
    df["direction"] = df["direction"].fillna("hold")
    df["direction_idx"] = df["direction_idx"].fillna(2).astype(int)
    
    # Remove helper columns
    df = df.drop(columns=["future_price", "future_return"])
    
    return df


def create_direction_labels_for_neural(
    df: pd.DataFrame,
    price_col: str = "close",
    horizon: int = 24,
    min_profit_threshold: float = 0.015,
    fees: float = 0.001
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Create direction labels for neural network training.
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price
        horizon: Prediction horizon
        min_profit_threshold: Minimum profit threshold
        fees: Trading fee rate
        
    Returns:
        Tuple of (direction_labels, labeled_df) where direction_labels is array of indices (0=buy, 1=sell, 2=hold)
    """
    labeled_df = label_with_guaranteed_profit(
        df,
        price_col=price_col,
        horizon=horizon,
        min_profit_threshold=min_profit_threshold,
        fees=fees
    )
    
    direction_labels = labeled_df["direction_idx"].values
    
    return direction_labels, labeled_df


def calculate_label_statistics(labeled_df: pd.DataFrame) -> dict:
    """Calculate statistics about the labels.
    
    Args:
        labeled_df: DataFrame with labels
        
    Returns:
        Dictionary with label statistics
    """
    stats = {}
    
    total = len(labeled_df)
    if total == 0:
        return stats
    
    buy_count = (labeled_df["direction"] == "buy").sum()
    sell_count = (labeled_df["direction"] == "sell").sum()
    hold_count = (labeled_df["direction"] == "hold").sum()
    
    stats["total_samples"] = total
    stats["buy_count"] = buy_count
    stats["sell_count"] = sell_count
    stats["hold_count"] = hold_count
    stats["buy_ratio"] = buy_count / total
    stats["sell_ratio"] = sell_count / total
    stats["hold_ratio"] = hold_count / total
    
    # Profit statistics
    if "expected_profit_buy" in labeled_df.columns:
        profitable_buys = labeled_df[labeled_df["is_profitable_buy"] == 1]
        if len(profitable_buys) > 0:
            stats["avg_buy_profit"] = profitable_buys["expected_profit_buy"].mean()
            stats["median_buy_profit"] = profitable_buys["expected_profit_buy"].median()
            stats["min_buy_profit"] = profitable_buys["expected_profit_buy"].min()
            stats["max_buy_profit"] = profitable_buys["expected_profit_buy"].max()
    
    if "expected_profit_sell" in labeled_df.columns:
        profitable_sells = labeled_df[labeled_df["is_profitable_sell"] == 1]
        if len(profitable_sells) > 0:
            stats["avg_sell_profit"] = profitable_sells["expected_profit_sell"].mean()
            stats["median_sell_profit"] = profitable_sells["expected_profit_sell"].median()
            stats["min_sell_profit"] = profitable_sells["expected_profit_sell"].min()
            stats["max_sell_profit"] = profitable_sells["expected_profit_sell"].max()
    
    return stats
