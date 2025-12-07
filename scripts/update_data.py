"""Script to update database with latest LunarCrush data."""

import sys
import os
import argparse
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_engine, save_data
from app.data_loader import validate_data
from app.utils import format_timestamp
from sqlalchemy import text
import pandas as pd

# Try to use requests for direct API calls
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    print("⚠️  Package 'requests' not installed. Install with: pip install requests")

# Try to use lunarcrush package
try:
    from lunarcrush import LunarCrush
    LUNARCRUSH_AVAILABLE = True
except ImportError:
    LUNARCRUSH_AVAILABLE = False


def get_last_timestamp() -> int:
    """Get last timestamp from database."""
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text("SELECT MAX(time) FROM btc_data"))
        last_time = result.scalar()
    return last_time or 0


def fetch_data_via_api(api_key: Optional[str], start_time: int, end_time: int) -> Optional[pd.DataFrame]:
    """Fetch data from LunarCrush API v2 using direct HTTP requests."""
    if not REQUESTS_AVAILABLE:
        print("❌ 'requests' package required for API calls")
        return None
    
    base_url = "https://api.lunarcrush.com/v2"
    symbol = "BTC"
    interval = "hour"
    
    # Build URL
    params = {
        "data": "assets",
        "symbol": symbol,
        "interval": interval,
        "start": start_time,
        "end": end_time,
    }
    
    if api_key:
        params["key"] = api_key
    
    print(f"📡 Fetching data from LunarCrush API...")
    print(f"   URL: {base_url}")
    print(f"   Symbol: {symbol}")
    print(f"   Interval: {interval}")
    print(f"   Start: {format_timestamp(start_time)}")
    print(f"   End: {format_timestamp(end_time)}")
    
    try:
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if not data or "data" not in data or len(data["data"]) == 0:
            print("⚠️  No data received from API")
            return None
        
        asset_data = data["data"][0]
        
        if "timeSeries" not in asset_data:
            print("⚠️  No timeSeries in API response")
            print(f"   Available keys: {list(asset_data.keys())}")
            return None
        
        time_series = asset_data["timeSeries"]
        
        if not time_series:
            print("⚠️  Empty timeSeries")
            return None
        
        print(f"✅ Received {len(time_series)} data points")
        
        # Convert to DataFrame
        records = []
        for entry in time_series:
            record = {
                "time": entry.get("time"),
                "close": entry.get("close"),
                "volume": entry.get("volume"),
                "market_cap": entry.get("market_cap"),
                "high": entry.get("high"),
                "low": entry.get("low"),
                "open": entry.get("open"),
                "volume_24h": entry.get("volume_24h"),
            }
            
            # Add social metrics if available
            social_fields = [
                "reddit_posts", "reddit_posts_score", "reddit_comments", "reddit_comments_score",
                "tweets", "tweet_spam", "tweet_followers", "tweet_quotes", "tweet_retweets",
                "tweet_replies", "tweet_favorites", "tweet_sentiment1", "tweet_sentiment2",
                "tweet_sentiment3", "tweet_sentiment4", "tweet_sentiment5",
                "tweet_sentiment_impact1", "tweet_sentiment_impact2", "tweet_sentiment_impact3",
                "tweet_sentiment_impact4", "tweet_sentiment_impact5", "social_score",
                "average_sentiment", "news", "price_score", "social_impact_score",
                "correlation_rank", "galaxy_score", "volatility", "alt_rank",
                "social_volume", "social_volume_global", "social_dominance",
                "market_cap_global", "market_dominance", "contributors_active",
                "contributors_created", "interactions", "posts_active", "posts_created",
                "sentiment", "spam", "circulating_supply", "social_contributors",
                "url_shares", "medium", "youtube"
            ]
            
            for field in social_fields:
                record[field] = entry.get(field, 0)
            
            records.append(record)
        
        df = pd.DataFrame(records)
        
        if len(df) == 0:
            print("⚠️  No records created from API response")
            return None
        
        return df
        
    except requests.exceptions.RequestException as e:
        print(f"❌ API request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"   Status code: {e.response.status_code}")
            print(f"   Response: {e.response.text[:200]}")
        return None
    except Exception as e:
        print(f"❌ Error processing API response: {e}")
        return None


def update_data_from_lunarcrush(api_key: Optional[str] = None, start_time: Optional[int] = None):
    """Update data from LunarCrush API."""
    # Get last timestamp if not provided
    if start_time is None:
        start_time = get_last_timestamp()
        if start_time == 0:
            print("⚠️  No existing data found. Starting from 2020-01-01.")
            start_time = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp())
    
    print(f"📅 Starting update from: {format_timestamp(start_time)}")
    
    # Calculate end time (current time)
    end_time = int(datetime.now(timezone.utc).timestamp())
    
    # Fetch data
    df = fetch_data_via_api(api_key, start_time, end_time)
    
    if df is None or len(df) == 0:
        print("❌ No data fetched")
        return False
    
    # Validate and clean data
    df = validate_data(df)
    
    # Filter to only new data (after start_time)
    df = df[df['time'] > start_time].copy()
    
    if len(df) == 0:
        print("✅ No new data to add (all data already in database)")
        return True
    
    print(f"📥 Adding {len(df)} new records...")
    
    # Save to database
    try:
        save_data(df, if_exists="append")
        print(f"✅ Successfully added {len(df)} records!")
        
        # Show summary
        print(f"\n📊 Update Summary:")
        print(f"   New records: {len(df)}")
        print(f"   Time range: {format_timestamp(df['time'].min())} to {format_timestamp(df['time'].max())}")
        print(f"   Price range: ${df['close'].min():,.2f} - ${df['close'].max():,.2f}")
        
        return True
    except Exception as e:
        print(f"❌ Error saving to database: {e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update database with latest LunarCrush data")
    parser.add_argument(
        "--api-key",
        type=str,
        help="LunarCrush API key (default: from LUNARCRUSH_API_KEY env var)"
    )
    parser.add_argument(
        "--start-time",
        type=int,
        help="Start timestamp (default: last record in DB)"
    )
    
    args = parser.parse_args()
    
    # Get API key from environment or argument
    api_key = args.api_key or os.getenv("LUNARCRUSH_API_KEY")
    
    if not api_key:
        print("⚠️  No API key provided. Using free tier (limited access).")
        print("   Set LUNARCRUSH_API_KEY environment variable or use --api-key")
        response = input("Continue without API key? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            sys.exit(1)
    
    success = update_data_from_lunarcrush(api_key=api_key, start_time=args.start_time)
    
    if not success:
        sys.exit(1)
