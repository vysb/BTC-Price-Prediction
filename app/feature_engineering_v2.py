"""Improved feature engineering with better profit calculation."""

import pandas as pd
import numpy as np
from typing import Optional, Literal
from app.feature_engineering import (
    add_technical_indicators,
    add_social_features,
    calculate_rsi,
    calculate_macd,
    calculate_bollinger_bands,
    calculate_obv,
    get_feature_columns
)


def calculate_profit_targets_v2(
    df: pd.DataFrame,
    price_col: str = "close",
    horizon: int = 24,
    fees: float = 0.001
) -> pd.DataFrame:
    """Calculate profit targets using forward-looking approach (for training only).
    
    This version calculates actual future returns more accurately.
    """
    df = df.copy()
    df = df.sort_values("time").reset_index(drop=True)
    
    # Initialize profit columns
    df["profit_buy"] = 0.0
    df["profit_sell"] = 0.0
    df["profit_hold"] = 0.0
    
    # Calculate future returns
    df["future_price"] = df[price_col].shift(-horizon)
    df["future_return"] = (df["future_price"] - df[price_col]) / df[price_col]
    
    # Buy profit: if price goes up
    df["profit_buy"] = df["future_return"] - fees
    
    # Sell profit: if price goes down (short)
    df["profit_sell"] = -df["future_return"] - fees
    
    # Hold profit: always 0
    df["profit_hold"] = 0.0
    
    # Fill NaN with 0 (for rows where future price is not available)
    df["profit_buy"] = df["profit_buy"].fillna(0.0).replace([np.inf, -np.inf], 0.0)
    df["profit_sell"] = df["profit_sell"].fillna(0.0).replace([np.inf, -np.inf], 0.0)
    df["profit_hold"] = df["profit_hold"].fillna(0.0)
    
    # Remove helper columns
    df = df.drop(columns=["future_price", "future_return"])
    
    return df


def calculate_direction_targets(
    df: pd.DataFrame,
    price_col: str = "close",
    horizon: int = 24,
    threshold: float = 0.01
) -> pd.DataFrame:
    """Calculate direction targets (up/down/hold) instead of profit.
    
    This is simpler and may be more robust.
    """
    df = df.copy()
    df = df.sort_values("time").reset_index(drop=True)
    
    # Calculate future return
    df["future_price"] = df[price_col].shift(-horizon)
    df["future_return"] = (df["future_price"] - df[price_col]) / df[price_col]
    
    # Classify direction
    df["direction"] = "hold"
    df.loc[df["future_return"] > threshold, "direction"] = "up"
    df.loc[df["future_return"] < -threshold, "direction"] = "down"
    
    # Convert to profit-like targets for compatibility
    df["profit_buy"] = 0.0
    df["profit_sell"] = 0.0
    df["profit_hold"] = 0.0
    
    df.loc[df["direction"] == "up", "profit_buy"] = 1.0
    df.loc[df["direction"] == "down", "profit_sell"] = 1.0
    df.loc[df["direction"] == "hold", "profit_hold"] = 1.0
    
    # Fill NaN
    df["profit_buy"] = df["profit_buy"].fillna(0.0)
    df["profit_sell"] = df["profit_sell"].fillna(0.0)
    df["profit_hold"] = df["profit_hold"].fillna(0.0)
    
    # Remove helper columns
    df = df.drop(columns=["future_price", "future_return", "direction"])
    
    return df


def add_momentum_features(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Add momentum-based features."""
    df = df.copy()
    
    # Price momentum
    df["momentum_1"] = df[price_col].pct_change(1)
    df["momentum_3"] = df[price_col].pct_change(3)
    df["momentum_7"] = df[price_col].pct_change(7)
    df["momentum_14"] = df[price_col].pct_change(14)
    
    # Rate of change
    df["roc_7"] = (df[price_col] - df[price_col].shift(7)) / df[price_col].shift(7)
    df["roc_14"] = (df[price_col] - df[price_col].shift(14)) / df[price_col].shift(14)
    df["roc_30"] = (df[price_col] - df[price_col].shift(30)) / df[price_col].shift(30)
    
    # Price position in range
    df["price_position_7"] = (df[price_col] - df[price_col].rolling(7).min()) / (
        df[price_col].rolling(7).max() - df[price_col].rolling(7).min() + 1e-8
    )
    df["price_position_30"] = (df[price_col] - df[price_col].rolling(30).min()) / (
        df[price_col].rolling(30).max() - df[price_col].rolling(30).min() + 1e-8
    )
    
    # Trend strength
    df["trend_strength_7"] = df[price_col].rolling(7).apply(
        lambda x: 1 if (x.iloc[-1] > x.iloc[0]) else -1 if (x.iloc[-1] < x.iloc[0]) else 0
    )
    df["trend_strength_30"] = df[price_col].rolling(30).apply(
        lambda x: 1 if (x.iloc[-1] > x.iloc[0]) else -1 if (x.iloc[-1] < x.iloc[0]) else 0
    )
    
    return df


def add_volatility_features(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Add volatility-based features."""
    df = df.copy()
    
    # Realized volatility
    returns = df[price_col].pct_change()
    df["volatility_7"] = returns.rolling(7).std()
    df["volatility_14"] = returns.rolling(14).std()
    df["volatility_30"] = returns.rolling(30).std()
    
    # Volatility ratio
    df["vol_ratio_7_30"] = df["volatility_7"] / (df["volatility_30"] + 1e-8)
    
    # High-low range
    if "high" in df.columns and "low" in df.columns:
        df["hl_range"] = (df["high"] - df["low"]) / df[price_col]
        df["hl_range_7"] = df["hl_range"].rolling(7).mean()
    else:
        # Approximate using rolling max/min
        df["hl_range"] = (
            df[price_col].rolling(7).max() - df[price_col].rolling(7).min()
        ) / df[price_col]
    
    return df


def prepare_features_v2(
    df: pd.DataFrame,
    include_targets: bool = True,
    target_type: Literal["profit", "direction"] = "profit",
    horizon: int = 24,
    buy_threshold: float = 0.02,
    sell_threshold: float = 0.02
) -> pd.DataFrame:
    """Prepare features with improved engineering."""
    df = df.copy()
    
    # Add technical indicators
    df = add_technical_indicators(df)
    
    # Add social features
    df = add_social_features(df)
    
    # Add momentum features
    df = add_momentum_features(df)
    
    # Add volatility features
    df = add_volatility_features(df)
    
    # Calculate targets
    if include_targets:
        if target_type == "direction":
            df = calculate_direction_targets(df, horizon=horizon, threshold=0.01)
        else:
            df = calculate_profit_targets_v2(df, horizon=horizon)
    
    # Drop rows with NaN
    df = df.dropna().reset_index(drop=True)
    
    return df
