"""Improved feature engineering with better profit calculation."""

import pandas as pd
import numpy as np
from typing import Optional, Literal
from scipy.signal import find_peaks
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


def calculate_atr(df: pd.DataFrame, period: int = 14, price_col: str = "close") -> pd.Series:
    """Calculate Average True Range (ATR)."""
    if "high" in df.columns and "low" in df.columns:
        high = df["high"]
        low = df["low"]
        close = df[price_col]
    else:
        # Approximate using rolling max/min
        high = df[price_col].rolling(7).max()
        low = df[price_col].rolling(7).min()
        close = df[price_col]
    
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    
    return atr


def calculate_adx(df: pd.DataFrame, period: int = 14, price_col: str = "close") -> pd.Series:
    """Calculate Average Directional Index (ADX)."""
    if "high" not in df.columns or "low" not in df.columns:
        # Return zeros if high/low not available
        return pd.Series(0.0, index=df.index)
    
    high = df["high"]
    low = df["low"]
    close = df[price_col]
    
    # Calculate +DM and -DM
    plus_dm = high.diff()
    minus_dm = -low.diff()
    
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm < 0] = 0
    
    # Calculate True Range
    tr = calculate_atr(df, period=1, price_col=price_col)
    
    # Calculate smoothed +DM and -DM
    atr = calculate_atr(df, period=period, price_col=price_col)
    
    plus_di = 100 * (plus_dm.rolling(period).sum() / atr)
    minus_di = 100 * (minus_dm.rolling(period).sum() / atr)
    
    # Calculate DX
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-8)
    
    # Calculate ADX
    adx = dx.rolling(window=period).mean()
    
    return adx.fillna(0)


def calculate_stochastic(
    df: pd.DataFrame, 
    k_period: int = 14, 
    d_period: int = 3,
    price_col: str = "close"
) -> pd.DataFrame:
    """Calculate Stochastic Oscillator (%K and %D)."""
    if "high" in df.columns and "low" in df.columns:
        high = df["high"]
        low = df["low"]
        close = df[price_col]
    else:
        high = df[price_col].rolling(7).max()
        low = df[price_col].rolling(7).min()
        close = df[price_col]
    
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()
    
    k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low + 1e-8))
    d_percent = k_percent.rolling(window=d_period).mean()
    
    return pd.DataFrame({
        "stoch_k": k_percent,
        "stoch_d": d_percent
    })


def calculate_williams_r(
    df: pd.DataFrame, 
    period: int = 14,
    price_col: str = "close"
) -> pd.Series:
    """Calculate Williams %R indicator."""
    if "high" in df.columns and "low" in df.columns:
        high = df["high"]
        low = df["low"]
        close = df[price_col]
    else:
        high = df[price_col].rolling(7).max()
        low = df[price_col].rolling(7).min()
        close = df[price_col]
    
    highest_high = high.rolling(window=period).max()
    lowest_low = low.rolling(window=period).min()
    
    wr = -100 * ((highest_high - close) / (highest_high - lowest_low + 1e-8))
    
    return wr


def calculate_cci(
    df: pd.DataFrame, 
    period: int = 20,
    price_col: str = "close"
) -> pd.Series:
    """Calculate Commodity Channel Index (CCI)."""
    if "high" in df.columns and "low" in df.columns:
        typical_price = (df["high"] + df["low"] + df[price_col]) / 3
    else:
        typical_price = df[price_col]
    
    sma = typical_price.rolling(window=period).mean()
    mad = typical_price.rolling(window=period).apply(
        lambda x: np.abs(x - x.mean()).mean()
    )
    
    cci = (typical_price - sma) / (0.015 * mad + 1e-8)
    
    return cci


def add_advanced_technical_indicators(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Add advanced technical indicators."""
    df = df.copy()
    
    # ATR
    df["atr_14"] = calculate_atr(df, period=14, price_col=price_col)
    df["atr_7"] = calculate_atr(df, period=7, price_col=price_col)
    
    # ADX
    df["adx_14"] = calculate_adx(df, period=14, price_col=price_col)
    
    # Stochastic
    stoch = calculate_stochastic(df, k_period=14, d_period=3, price_col=price_col)
    df["stoch_k"] = stoch["stoch_k"]
    df["stoch_d"] = stoch["stoch_d"]
    
    # Williams %R
    df["williams_r"] = calculate_williams_r(df, period=14, price_col=price_col)
    
    # CCI
    df["cci_20"] = calculate_cci(df, period=20, price_col=price_col)
    df["cci_14"] = calculate_cci(df, period=14, price_col=price_col)
    
    return df


def add_statistical_features(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Add statistical features."""
    df = df.copy()
    
    # Autocorrelation at different lags
    returns = df[price_col].pct_change()
    for lag in [1, 7, 14, 30]:
        if len(returns) > lag:
            autocorr = returns.rolling(window=min(30, len(returns))).apply(
                lambda x: x.autocorr(lag=lag) if len(x) > lag else 0
            )
            df[f"autocorr_{lag}"] = autocorr.fillna(0)
    
    # Rolling statistics: skewness and kurtosis
    for window in [7, 14, 30]:
        df[f"skewness_{window}"] = returns.rolling(window=window).skew()
        # Use apply for kurtosis since Rolling doesn't have kurtosis() method
        df[f"kurtosis_{window}"] = returns.rolling(window=window).apply(
            lambda x: x.kurtosis() if len(x) > 0 else 0.0, raw=False
        )
    
    # Z-score normalization
    for window in [7, 14, 30]:
        sma = df[price_col].rolling(window=window).mean()
        std = df[price_col].rolling(window=window).std()
        df[f"zscore_{window}"] = (df[price_col] - sma) / (std + 1e-8)
    
    # Volatility of volatility
    volatility = returns.rolling(7).std()
    df["vol_of_vol_7"] = volatility.rolling(7).std()
    df["vol_of_vol_14"] = volatility.rolling(14).std()
    
    return df


def add_market_structure_features(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Add market structure features."""
    df = df.copy()
    
    # Support/Resistance levels (local minima/maxima)
    for window in [7, 14, 30]:
        # Local minima (support)
        df[f"support_{window}"] = df[price_col].rolling(window=window).min()
        # Local maxima (resistance)
        df[f"resistance_{window}"] = df[price_col].rolling(window=window).max()
        
        # Distance to support/resistance
        df[f"dist_to_support_{window}"] = (df[price_col] - df[f"support_{window}"]) / df[price_col]
        df[f"dist_to_resistance_{window}"] = (df[f"resistance_{window}"] - df[price_col]) / df[price_col]
    
    # Price position in range (already exists but enhance)
    for window in [7, 14, 30]:
        rolling_min = df[price_col].rolling(window=window).min()
        rolling_max = df[price_col].rolling(window=window).max()
        df[f"price_position_{window}"] = (
            (df[price_col] - rolling_min) / (rolling_max - rolling_min + 1e-8)
        )
    
    # Enhanced trend strength
    for window in [7, 14, 30]:
        # Linear regression slope as trend strength
        def calc_slope(x):
            if len(x) < 2:
                return 0
            y = np.arange(len(x))
            slope = np.polyfit(y, x.values, 1)[0]
            return slope / x.iloc[0] if x.iloc[0] != 0 else 0
        
        df[f"trend_slope_{window}"] = df[price_col].rolling(window=window).apply(calc_slope, raw=False)
    
    # Volume-price divergence (if volume available)
    if "volume" in df.columns:
        price_change = df[price_col].pct_change()
        volume_change = df["volume"].pct_change()
        df["volume_price_divergence"] = price_change - volume_change
        df["volume_price_divergence_7"] = df["volume_price_divergence"].rolling(7).mean()
    
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal features."""
    df = df.copy()
    
    # Convert time to datetime
    if "time" in df.columns:
        df["datetime"] = pd.to_datetime(df["time"], unit="s")
        
        # Day of week (0=Monday, 6=Sunday)
        df["day_of_week"] = df["datetime"].dt.dayofweek
        
        # Hour of day (if hourly data)
        df["hour"] = df["datetime"].dt.hour
        
        # Cyclical encoding for day of week
        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        
        # Cyclical encoding for hour
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        
        # Day of month
        df["day_of_month"] = df["datetime"].dt.day
        
        # Is end of month (last 3 days)
        df["is_month_end"] = (df["datetime"].dt.day >= 28).astype(int)
        
        # Is end of quarter (last month of quarter)
        df["is_quarter_end"] = (df["datetime"].dt.month % 3 == 0).astype(int)
        
        # Days since start of month
        df["days_since_month_start"] = df["datetime"].dt.day
        
        # Days since start of quarter
        df["days_since_quarter_start"] = (
            (df["datetime"].dt.month - 1) % 3 * 30 + df["datetime"].dt.day
        )
    
    return df


def add_extrema_features(
    df: pd.DataFrame,
    price_col: str = "close",
    window: int = 5,
    lookback: int = 30
) -> pd.DataFrame:
    """Add features specific to extrema detection.
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price
        window: Window size for local extrema detection
        lookback: Lookback period for finding nearest extrema
    
    Returns:
        DataFrame with added extrema features
    """
    df = df.copy()
    df = df.sort_values("time").reset_index(drop=True)
    
    prices = df[price_col].values
    
    # Find local minima and maxima indices
    # Local minima (inverted prices)
    inverted_prices = -prices
    min_prominence = prices * 0.01  # 1% prominence
    minima_indices, _ = find_peaks(
        inverted_prices,
        distance=window,
        prominence=min_prominence
    )
    
    # Local maxima
    maxima_indices, _ = find_peaks(
        prices,
        distance=window,
        prominence=min_prominence
    )
    
    # Distance to nearest local minimum
    df["dist_to_min"] = np.nan
    for i in range(len(df)):
        if len(minima_indices) > 0:
            distances = np.abs(minima_indices - i)
            nearest_min_idx = minima_indices[np.argmin(distances)]
            df.loc[i, "dist_to_min"] = abs(i - nearest_min_idx)
            # Price distance to nearest minimum
            if nearest_min_idx < len(prices):
                price_dist = (prices[i] - prices[nearest_min_idx]) / prices[nearest_min_idx]
                df.loc[i, "price_dist_to_min"] = price_dist
        else:
            df.loc[i, "dist_to_min"] = lookback
            df.loc[i, "price_dist_to_min"] = 0.0
    
    # Distance to nearest local maximum
    df["dist_to_max"] = np.nan
    for i in range(len(df)):
        if len(maxima_indices) > 0:
            distances = np.abs(maxima_indices - i)
            nearest_max_idx = maxima_indices[np.argmin(distances)]
            df.loc[i, "dist_to_max"] = abs(i - nearest_max_idx)
            # Price distance to nearest maximum
            if nearest_max_idx < len(prices):
                price_dist = (prices[nearest_max_idx] - prices[i]) / prices[i]
                df.loc[i, "price_dist_to_max"] = price_dist
        else:
            df.loc[i, "dist_to_max"] = lookback
            df.loc[i, "price_dist_to_max"] = 0.0
    
    # Is near local minimum (within window)
    df["is_near_min"] = (df["dist_to_min"] <= window).astype(int)
    
    # Is near local maximum (within window)
    df["is_near_max"] = (df["dist_to_max"] <= window).astype(int)
    
    # Overbought/Oversold indicators (combine multiple indicators)
    # RSI-based
    if "rsi_14" in df.columns:
        df["is_oversold_rsi"] = (df["rsi_14"] < 30).astype(int)
        df["is_overbought_rsi"] = (df["rsi_14"] > 70).astype(int)
        df["rsi_extreme"] = ((df["rsi_14"] < 20) | (df["rsi_14"] > 80)).astype(int)
    
    # Stochastic-based
    if "stoch_k" in df.columns:
        df["is_oversold_stoch"] = (df["stoch_k"] < 20).astype(int)
        df["is_overbought_stoch"] = (df["stoch_k"] > 80).astype(int)
    
    # Williams %R-based
    if "williams_r" in df.columns:
        df["is_oversold_wr"] = (df["williams_r"] < -80).astype(int)
        df["is_overbought_wr"] = (df["williams_r"] > -20).astype(int)
    
    # Combined overbought/oversold score
    oversold_score = 0
    overbought_score = 0
    
    if "is_oversold_rsi" in df.columns:
        oversold_score += df["is_oversold_rsi"]
    if "is_oversold_stoch" in df.columns:
        oversold_score += df["is_oversold_stoch"]
    if "is_oversold_wr" in df.columns:
        oversold_score += df["is_oversold_wr"]
    
    if "is_overbought_rsi" in df.columns:
        overbought_score += df["is_overbought_rsi"]
    if "is_overbought_stoch" in df.columns:
        overbought_score += df["is_overbought_stoch"]
    if "is_overbought_wr" in df.columns:
        overbought_score += df["is_overbought_wr"]
    
    df["oversold_score"] = oversold_score
    df["overbought_score"] = overbought_score
    df["is_oversold"] = (oversold_score >= 2).astype(int)
    df["is_overbought"] = (overbought_score >= 2).astype(int)
    
    # Price position relative to recent extrema
    for period in [7, 14, 30]:
        rolling_min = df[price_col].rolling(window=period).min()
        rolling_max = df[price_col].rolling(window=period).max()
        
        # Distance to rolling min/max
        df[f"dist_to_rolling_min_{period}"] = (df[price_col] - rolling_min) / (rolling_min + 1e-8)
        df[f"dist_to_rolling_max_{period}"] = (rolling_max - df[price_col]) / (df[price_col] + 1e-8)
        
        # Is at rolling min/max
        df[f"is_at_rolling_min_{period}"] = (df[price_col] <= rolling_min * 1.001).astype(int)
        df[f"is_at_rolling_max_{period}"] = (df[price_col] >= rolling_max * 0.999).astype(int)
    
    # Trend change indicators (potential extrema formation)
    for period in [3, 5, 7]:
        # Price change direction
        price_change = df[price_col].pct_change(period)
        price_change_prev = df[price_col].pct_change(period).shift(period)
        
        # Trend reversal: positive to negative (potential max) or negative to positive (potential min)
        df[f"trend_reversal_{period}"] = (
            ((price_change > 0) & (price_change_prev < 0)) |  # Potential max
            ((price_change < 0) & (price_change_prev > 0))   # Potential min
        ).astype(int)
    
    # Volatility at extrema (extrema often form during high volatility)
    if "volatility_7" in df.columns:
        vol_ma = df["volatility_7"].rolling(window=14).mean()
        df["volatility_spike"] = (df["volatility_7"] > vol_ma * 1.5).astype(int)
        df["volatility_at_extrema"] = (
            ((df["is_near_min"] == 1) | (df["is_near_max"] == 1)) & 
            (df["volatility_spike"] == 1)
        ).astype(int)
    
    # Volume confirmation (if volume available)
    if "volume" in df.columns:
        vol_ma = df["volume"].rolling(window=14).mean()
        df["volume_spike"] = (df["volume"] > vol_ma * 1.5).astype(int)
        df["volume_at_extrema"] = (
            ((df["is_near_min"] == 1) | (df["is_near_max"] == 1)) & 
            (df["volume_spike"] == 1)
        ).astype(int)
    
    # Extrema pattern: sequence of minima/maxima
    df["extrema_pattern"] = 0  # 0 = no pattern, 1 = min, 2 = max
    df.loc[df["is_near_min"] == 1, "extrema_pattern"] = 1
    df.loc[df["is_near_max"] == 1, "extrema_pattern"] = 2
    
    # Fill NaN values
    extrema_cols = [col for col in df.columns if col.startswith(("dist_to_", "price_dist_to_", "is_near_", "is_oversold", "is_overbought", "oversold_score", "overbought_score", "dist_to_rolling_", "is_at_rolling_", "trend_reversal_", "volatility_", "volume_", "extrema_pattern"))]
    for col in extrema_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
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
    
    # Add advanced technical indicators
    df = add_advanced_technical_indicators(df)
    
    # Add social features
    df = add_social_features(df)
    
    # Add momentum features
    df = add_momentum_features(df)
    
    # Add volatility features
    df = add_volatility_features(df)
    
    # Add statistical features
    df = add_statistical_features(df)
    
    # Add market structure features
    df = add_market_structure_features(df)
    
    # Add temporal features
    df = add_temporal_features(df)
    
    # Add extrema-specific features
    price_col_name = "close" if "close" in df.columns else df.columns[0]
    df = add_extrema_features(df, price_col=price_col_name)
    
    # Calculate targets
    if include_targets:
        if target_type == "direction":
            df = calculate_direction_targets(df, horizon=horizon, threshold=0.01)
        else:
            df = calculate_profit_targets_v2(df, horizon=horizon)
    
    # Drop rows with NaN
    df = df.dropna().reset_index(drop=True)
    
    return df
