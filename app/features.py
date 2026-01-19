"""Feature engineering for BTC price prediction."""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.preprocessing import MinMaxScaler


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators to DataFrame.
    
    Args:
        df: DataFrame with 'close', 'high', 'low', 'volume' columns
        
    Returns:
        DataFrame with added technical indicators
    """
    df = df.copy()
    
    # Ensure required columns exist
    if 'close' not in df.columns:
        raise ValueError("DataFrame must have 'close' column")
    
    # Use 'close' for high/low if not available
    if 'high' not in df.columns:
        df['high'] = df['close']
    if 'low' not in df.columns:
        df['low'] = df['close']
    if 'volume' not in df.columns:
        df['volume'] = 0
    
    # Moving averages (SMA)
    df['sma_7'] = df['close'].rolling(window=7).mean()
    df['sma_14'] = df['close'].rolling(window=14).mean()
    df['sma_30'] = df['close'].rolling(window=30).mean()
    
    # Exponential Moving Averages (EMA)
    df['ema_7'] = df['close'].ewm(span=7, adjust=False).mean()
    df['ema_14'] = df['close'].ewm(span=14, adjust=False).mean()
    df['ema_30'] = df['close'].ewm(span=30, adjust=False).mean()
    
    # RSI (Relative Strength Index)
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # Bollinger Bands
    bb_period = 20
    bb_std = 2
    df['bb_middle'] = df['close'].rolling(window=bb_period).mean()
    bb_std_val = df['close'].rolling(window=bb_period).std()
    df['bb_upper'] = df['bb_middle'] + (bb_std_val * bb_std)
    df['bb_lower'] = df['bb_middle'] - (bb_std_val * bb_std)
    
    # ATR (Average True Range)
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    df['atr'] = true_range.rolling(window=14).mean()
    
    # Volume indicators
    if 'volume' in df.columns and df['volume'].sum() > 0:
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
    else:
        df['volume_sma'] = 0
    
    # Price change features
    df['price_change'] = df['close'].pct_change()
    df['price_change_abs'] = df['close'].diff()
    
    # Lag features
    for lag in [1, 2, 3, 5, 7]:
        df[f'close_lag_{lag}'] = df['close'].shift(lag)
        df[f'volume_lag_{lag}'] = df['volume'].shift(lag) if 'volume' in df.columns else 0
    
    # Rolling statistics
    df['close_rolling_mean_7'] = df['close'].rolling(window=7).mean()
    df['close_rolling_std_7'] = df['close'].rolling(window=7).std()
    df['close_rolling_max_7'] = df['close'].rolling(window=7).max()
    df['close_rolling_min_7'] = df['close'].rolling(window=7).min()
    
    # Fill NaN values
    df = df.bfill().ffill().fillna(0)
    
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features from timestamp.
    
    Args:
        df: DataFrame with 'time' column (Unix timestamp)
        
    Returns:
        DataFrame with added time features
    """
    df = df.copy()
    
    if 'time' not in df.columns:
        raise ValueError("DataFrame must have 'time' column")
    
    # Convert timestamp to datetime
    df['datetime'] = pd.to_datetime(df['time'], unit='s')
    
    # Extract time features
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['day_of_month'] = df['datetime'].dt.day
    df['month'] = df['datetime'].dt.month
    
    # Cyclical encoding for hour and day_of_week
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Drop datetime column
    df = df.drop(columns=['datetime'])
    
    return df


def prepare_sequences(
    df: pd.DataFrame,
    target_col: str,
    lookback: int = 60,
    forecast_horizons: list = [1, 24, 168]  # 1h, 1d, 1w
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare sequences for LSTM training.
    
    Args:
        df: DataFrame with features
        target_col: Target column name (e.g., 'close')
        lookback: Number of time steps to look back
        forecast_horizons: List of forecast horizons in hours [1h, 24h, 168h]
        
    Returns:
        Tuple of (X, y_price, y_trend) arrays
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    # Select feature columns (exclude time and target)
    exclude_cols = ['time', target_col, 'id', 'created_at']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    if len(feature_cols) == 0:
        raise ValueError("No feature columns found")
    
    # Normalize features
    scaler = MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    # Prepare sequences
    X, y_price, y_trend = [], [], []
    
    max_horizon = max(forecast_horizons)
    
    for i in range(lookback, len(df) - max_horizon):
        # Input sequence
        X.append(df_scaled[feature_cols].iloc[i-lookback:i].values)
        
        # Target values for different horizons
        price_targets = []
        trend_targets = []
        
        for horizon in forecast_horizons:
            if i + horizon < len(df):
                current_price = df[target_col].iloc[i]
                future_price = df[target_col].iloc[i + horizon]
                
                # Price prediction (normalized)
                price_targets.append(future_price)
                
                # Trend prediction (1 for up, 0 for down)
                trend = 1 if future_price > current_price else 0
                trend_targets.append(trend)
            else:
                price_targets.append(df[target_col].iloc[-1])
                trend_targets.append(0)
        
        y_price.append(price_targets)
        y_trend.append(trend_targets)
    
    return np.array(X), np.array(y_price), np.array(y_trend)


def create_targets(
    df: pd.DataFrame,
    target_col: str,
    forecast_horizons: list = [1, 24, 168]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create target DataFrames for price and trend prediction.
    
    Args:
        df: DataFrame with target column
        target_col: Target column name
        forecast_horizons: List of forecast horizons in hours
        
    Returns:
        Tuple of (price_targets, trend_targets) DataFrames
    """
    price_targets = pd.DataFrame(index=df.index)
    trend_targets = pd.DataFrame(index=df.index)
    
    for horizon in forecast_horizons:
        # Price target: future price
        price_targets[f'price_{horizon}h'] = df[target_col].shift(-horizon)
        
        # Trend target: 1 if price goes up, 0 if down
        current_price = df[target_col]
        future_price = df[target_col].shift(-horizon)
        trend_targets[f'trend_{horizon}h'] = (future_price > current_price).astype(int)
    
    return price_targets, trend_targets


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare all features for model training.
    
    Args:
        df: Raw DataFrame with time, close, and other columns
        
    Returns:
        DataFrame with all engineered features
    """
    df = df.copy()
    
    # Sort by time
    if 'time' in df.columns:
        df = df.sort_values('time').reset_index(drop=True)
    
    # Add technical indicators
    df = add_technical_indicators(df)
    
    # Add time features
    if 'time' in df.columns:
        df = add_time_features(df)
    
    # Remove any remaining NaN values
    df = df.bfill().ffill().fillna(0)
    
    return df
