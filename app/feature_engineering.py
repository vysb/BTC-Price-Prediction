"""Feature engineering and data interpolation."""

import pandas as pd
import numpy as np
from typing import Optional, Literal


def interpolate_to_interval(
    df: pd.DataFrame,
    interval: Literal["1h", "4h", "12h", "24h"] = "24h",
    price_col: str = "close"
) -> pd.DataFrame:
    """Interpolate price data to different time intervals."""
    if "time" not in df.columns:
        raise ValueError("DataFrame must have 'time' column")
    
    # Convert time to datetime
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("datetime")
    
    # Resample to desired interval
    interval_map = {
        "1h": "1H",
        "4h": "4H",
        "12h": "12H",
        "24h": "24H"
    }
    
    freq = interval_map[interval]
    
    # Resample with OHLC for price
    resampled = df.resample(freq).agg({
        price_col: "last",  # Use last price for close
        "volume": "sum",
        "market_cap": "last",
        # Social features - use mean or last
        "url_shares": "sum",
        "reddit_posts": "sum",
        "reddit_posts_score": "sum",
        "reddit_comments": "sum",
        "reddit_comments_score": "sum",
        "tweets": "sum",
        "tweet_spam": "sum",
        "tweet_followers": "mean",
        "tweet_quotes": "sum",
        "tweet_retweets": "sum",
        "tweet_replies": "sum",
        "tweet_favorites": "sum",
        "tweet_sentiment1": "mean",
        "tweet_sentiment2": "mean",
        "tweet_sentiment3": "mean",
        "tweet_sentiment4": "mean",
        "tweet_sentiment5": "mean",
        "tweet_sentiment_impact1": "mean",
        "tweet_sentiment_impact2": "mean",
        "tweet_sentiment_impact3": "mean",
        "tweet_sentiment_impact4": "mean",
        "tweet_sentiment_impact5": "mean",
        "social_score": "mean",
        "average_sentiment": "mean",
        "news": "sum",
        "price_score": "mean",
        "social_impact_score": "mean",
        "correlation_rank": "mean",
        "galaxy_score": "mean",
        "volatility": "mean",
        "alt_rank": "mean",
        "medium": "sum",
        "youtube": "sum",
        "social_contributors": "sum",
        "social_volume": "sum",
        "social_volume_global": "mean",
        "social_dominance": "mean",
        "market_cap_global": "mean",
        "market_dominance": "mean"
    })
    
    # Convert back to timestamp
    resampled["time"] = resampled.index.astype(np.int64) // 10**9
    resampled = resampled.reset_index(drop=True)
    
    return resampled


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI indicator."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """Calculate MACD indicator."""
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line
    return pd.DataFrame({
        "macd": macd,
        "signal": signal_line,
        "histogram": histogram
    })


def calculate_bollinger_bands(prices: pd.Series, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """Calculate Bollinger Bands."""
    sma = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    return pd.DataFrame({
        "upper": upper,
        "middle": sma,
        "lower": lower
    })


def calculate_obv(prices: pd.Series, volumes: pd.Series) -> pd.Series:
    """Calculate On-Balance Volume."""
    obv = (volumes * np.sign(prices.diff())).fillna(0).cumsum()
    return obv


def add_technical_indicators(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Add technical indicators to DataFrame."""
    df = df.copy()
    
    # Ensure data is sorted by time
    df = df.sort_values("time").reset_index(drop=True)
    
    # RSI
    df["rsi_14"] = calculate_rsi(df[price_col], period=14)
    df["rsi_7"] = calculate_rsi(df[price_col], period=7)
    
    # MACD
    macd = calculate_macd(df[price_col])
    df["macd"] = macd["macd"]
    df["macd_signal"] = macd["signal"]
    df["macd_hist"] = macd["histogram"]
    
    # Moving Averages
    df["sma_7"] = df[price_col].rolling(window=7).mean()
    df["sma_14"] = df[price_col].rolling(window=14).mean()
    df["sma_30"] = df[price_col].rolling(window=30).mean()
    df["ema_7"] = df[price_col].ewm(span=7, adjust=False).mean()
    df["ema_14"] = df[price_col].ewm(span=14, adjust=False).mean()
    df["ema_30"] = df[price_col].ewm(span=30, adjust=False).mean()
    
    # Bollinger Bands
    bb = calculate_bollinger_bands(df[price_col])
    df["bb_upper"] = bb["upper"]
    df["bb_middle"] = bb["middle"]
    df["bb_lower"] = bb["lower"]
    df["bb_width"] = (bb["upper"] - bb["lower"]) / bb["middle"]
    
    # Volume indicators
    if "volume" in df.columns:
        df["volume_sma"] = df["volume"].rolling(window=20).mean()
        df["volume_ratio"] = df["volume"] / (df["volume_sma"] + 1)
        df["obv"] = calculate_obv(df[price_col], df["volume"])
    
    # Price changes
    df["price_change"] = df[price_col].pct_change()
    df["price_change_abs"] = df[price_col].diff()
    df["volatility_7"] = df[price_col].rolling(window=7).std()
    df["volatility_30"] = df[price_col].rolling(window=30).std()
    
    # Returns
    df["returns_1"] = df[price_col].pct_change(1)
    df["returns_7"] = df[price_col].pct_change(7)
    df["returns_30"] = df[price_col].pct_change(30)
    
    return df


def add_social_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add social and sentiment features."""
    df = df.copy()
    
    # Normalize social metrics
    if "tweets" in df.columns:
        df["tweets_normalized"] = df["tweets"] / (df["tweets"].rolling(30).mean() + 1)
    
    if "reddit_posts" in df.columns:
        df["reddit_posts_normalized"] = df["reddit_posts"] / (df["reddit_posts"].rolling(30).mean() + 1)
    
    # Lag features for social metrics
    social_cols = ["tweets", "reddit_posts", "social_score", "average_sentiment"]
    for col in social_cols:
        if col in df.columns:
            df[f"{col}_lag_1"] = df[col].shift(1)
            df[f"{col}_lag_7"] = df[col].shift(7)
            df[f"{col}_lag_30"] = df[col].shift(30)
    
    # Rolling statistics for social data
    if "social_score" in df.columns:
        df["social_score_ma_7"] = df["social_score"].rolling(7).mean()
        df["social_score_ma_30"] = df["social_score"].rolling(30).mean()
        df["social_score_std_7"] = df["social_score"].rolling(7).std()
    
    if "average_sentiment" in df.columns:
        df["sentiment_ma_7"] = df["average_sentiment"].rolling(7).mean()
        df["sentiment_ma_30"] = df["average_sentiment"].rolling(30).mean()
    
    # Social volume features
    if "social_volume" in df.columns:
        df["social_volume_ma"] = df["social_volume"].rolling(7).mean()
        df["social_volume_ratio"] = df["social_volume"] / (df["social_volume_ma"] + 1)
    
    return df


def calculate_profit_targets(
    df: pd.DataFrame,
    price_col: str = "close",
    horizon: int = 24,
    buy_threshold: float = 0.02,
    sell_threshold: float = 0.02,
    fees: float = 0.001
) -> pd.DataFrame:
    """Calculate profit targets for buy/sell/hold actions.
    
    This function calculates potential profit for each action at each time point,
    using only past data (no data leakage).
    """
    df = df.copy()
    df = df.sort_values("time").reset_index(drop=True)
    
    # Initialize profit columns
    df["profit_buy"] = 0.0
    df["profit_sell"] = 0.0
    df["profit_hold"] = 0.0
    
    # Calculate future price (for target calculation only)
    df["price_future"] = df[price_col].shift(-horizon)
    
    # Calculate profit for each action
    # Buy: profit if price goes up
    price_diff = df["price_future"] - df[price_col]
    df["profit_buy"] = (price_diff / df[price_col]) - fees
    
    # Sell: profit if price goes down (short position)
    df["profit_sell"] = (-price_diff / df[price_col]) - fees
    
    # Hold: no profit
    df["profit_hold"] = 0.0
    
    # Fill NaN and infinity values with 0 (for rows where future price is not available)
    df["profit_buy"] = df["profit_buy"].fillna(0.0).replace([np.inf, -np.inf], 0.0)
    df["profit_sell"] = df["profit_sell"].fillna(0.0).replace([np.inf, -np.inf], 0.0)
    df["profit_hold"] = df["profit_hold"].fillna(0.0).replace([np.inf, -np.inf], 0.0)
    
    # Determine best action based on expected profit
    profit_cols = ["profit_buy", "profit_sell", "profit_hold"]
    df["max_profit"] = df[profit_cols].max(axis=1)
    df["best_action"] = df[profit_cols].idxmax(axis=1).str.replace("profit_", "")
    
    # Remove future price column (to prevent data leakage)
    df = df.drop(columns=["price_future"])
    
    return df


def prepare_features(
    df: pd.DataFrame,
    include_targets: bool = True,
    horizon: int = 24,
    buy_threshold: float = 0.02,
    sell_threshold: float = 0.02
) -> pd.DataFrame:
    """Prepare all features for model training."""
    df = df.copy()
    
    # Add technical indicators
    df = add_technical_indicators(df)
    
    # Add social features
    df = add_social_features(df)
    
    # Calculate profit targets if needed
    if include_targets:
        df = calculate_profit_targets(
            df,
            horizon=horizon,
            buy_threshold=buy_threshold,
            sell_threshold=sell_threshold
        )
    
    # Drop rows with NaN (from indicators)
    df = df.dropna().reset_index(drop=True)
    
    return df


def get_feature_columns(df: pd.DataFrame, exclude_cols: Optional[list] = None) -> list:
    """Get list of feature columns, excluding target and metadata."""
    if exclude_cols is None:
        exclude_cols = []
    
    # Default columns to exclude
    default_exclude = [
        "time", "datetime", "id", "created_at",
        "profit_buy", "profit_sell", "profit_hold",
        "action", "best_action", "max_profit"
    ]
    
    exclude_cols = list(set(exclude_cols + default_exclude))
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    return feature_cols
