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
    
    # Build aggregation dictionary dynamically based on available columns
    agg_dict = {
        price_col: "last",  # Use last price for close
    }
    
    # Price and volume fields
    if "volume" in df.columns:
        agg_dict["volume"] = "sum"
    if "volume_24h" in df.columns:
        agg_dict["volume_24h"] = "sum"
    if "market_cap" in df.columns:
        agg_dict["market_cap"] = "last"
    if "high" in df.columns:
        agg_dict["high"] = "max"
    if "low" in df.columns:
        agg_dict["low"] = "min"
    if "open" in df.columns:
        agg_dict["open"] = "first"
    
    # API v4 social fields
    for col in ["sentiment", "spam", "social_dominance", "galaxy_score", "alt_rank"]:
        if col in df.columns:
            agg_dict[col] = "mean"
    
    for col in ["contributors_active", "contributors_created", "interactions", 
                "posts_active", "posts_created"]:
        if col in df.columns:
            agg_dict[col] = "sum"
    
    # Legacy fields (optional, for backward compatibility)
    legacy_sum_fields = ["url_shares", "reddit_posts", "reddit_posts_score", 
                         "reddit_comments", "reddit_comments_score", "tweets",
                         "tweet_spam", "tweet_quotes", "tweet_retweets", 
                         "tweet_replies", "tweet_favorites", "news", "medium", 
                         "youtube", "social_contributors", "social_volume"]
    for col in legacy_sum_fields:
        if col in df.columns:
            agg_dict[col] = "sum"
    
    legacy_mean_fields = ["tweet_followers", "tweet_sentiment1", "tweet_sentiment2",
                          "tweet_sentiment3", "tweet_sentiment4", "tweet_sentiment5",
                          "tweet_sentiment_impact1", "tweet_sentiment_impact2",
                          "tweet_sentiment_impact3", "tweet_sentiment_impact4",
                          "tweet_sentiment_impact5", "social_score", "average_sentiment",
                          "price_score", "social_impact_score", "correlation_rank",
                          "volatility", "social_volume_global", "market_cap_global",
                          "market_dominance"]
    for col in legacy_mean_fields:
        if col in df.columns:
            agg_dict[col] = "mean"
    
    # Resample with aggregation
    resampled = df.resample(freq).agg(agg_dict)
    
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
    """Add social and sentiment features adapted for API v4 fields."""
    df = df.copy()
    
    # Available fields in API v4:
    # - sentiment, spam, social_dominance
    # - contributors_active, contributors_created, interactions
    # - posts_active, posts_created
    # - galaxy_score, alt_rank
    
    # Normalize social metrics (if available)
    if "posts_active" in df.columns:
        df["posts_active_normalized"] = df["posts_active"] / (df["posts_active"].rolling(30).mean() + 1)
    
    if "interactions" in df.columns:
        df["interactions_normalized"] = df["interactions"] / (df["interactions"].rolling(30).mean() + 1)
    
    # Lag features for available social metrics
    social_cols = [
        "sentiment", "spam", "social_dominance",
        "contributors_active", "interactions", "posts_active",
        "galaxy_score", "alt_rank"
    ]
    for col in social_cols:
        if col in df.columns:
            df[f"{col}_lag_1"] = df[col].shift(1)
            df[f"{col}_lag_7"] = df[col].shift(7)
            df[f"{col}_lag_30"] = df[col].shift(30)
    
    # Rolling statistics for sentiment
    if "sentiment" in df.columns:
        df["sentiment_ma_7"] = df["sentiment"].rolling(7).mean()
        df["sentiment_ma_30"] = df["sentiment"].rolling(30).mean()
        df["sentiment_std_7"] = df["sentiment"].rolling(7).std()
    
    # Rolling statistics for social dominance
    if "social_dominance" in df.columns:
        df["social_dominance_ma_7"] = df["social_dominance"].rolling(7).mean()
        df["social_dominance_ma_30"] = df["social_dominance"].rolling(30).mean()
        df["social_dominance_std_7"] = df["social_dominance"].rolling(7).std()
    
    # Galaxy score features
    if "galaxy_score" in df.columns:
        df["galaxy_score_ma_7"] = df["galaxy_score"].rolling(7).mean()
        df["galaxy_score_ma_30"] = df["galaxy_score"].rolling(30).mean()
        df["galaxy_score_std_7"] = df["galaxy_score"].rolling(7).std()
    
    # Contributors features
    if "contributors_active" in df.columns:
        df["contributors_active_ma"] = df["contributors_active"].rolling(7).mean()
        df["contributors_active_ratio"] = df["contributors_active"] / (df["contributors_active_ma"] + 1)
    
    # Interactions features
    if "interactions" in df.columns:
        df["interactions_ma"] = df["interactions"].rolling(7).mean()
        df["interactions_ratio"] = df["interactions"] / (df["interactions_ma"] + 1)
    
    # Posts features
    if "posts_active" in df.columns and "posts_created" in df.columns:
        df["posts_activity_ratio"] = df["posts_active"] / (df["posts_created"] + 1)
    
    # Legacy fields (optional, for backward compatibility)
    legacy_cols = ["tweets", "reddit_posts", "social_score", "average_sentiment", "social_volume"]
    for col in legacy_cols:
        if col in df.columns:
            df[f"{col}_lag_1"] = df[col].shift(1)
            df[f"{col}_lag_7"] = df[col].shift(7)
            df[f"{col}_lag_30"] = df[col].shift(30)
    
    if "social_score" in df.columns:
        df["social_score_ma_7"] = df["social_score"].rolling(7).mean()
        df["social_score_ma_30"] = df["social_score"].rolling(30).mean()
    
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
