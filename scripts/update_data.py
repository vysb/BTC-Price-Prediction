"""Script to update database with latest LunarCrush data."""

import sys
import os
import argparse
import time
import socket
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

# Load .env file if available
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass  # python-dotenv not installed, skip .env loading

from app.database import get_engine, save_data
from app.data_loader import validate_data
from app.utils import format_timestamp
from sqlalchemy import text
import pandas as pd

# Try to use requests for direct API calls
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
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


def resolve_dns_with_fallback(hostname: str) -> Optional[str]:
    """Try to resolve DNS with multiple DNS servers."""
    # Try system DNS first
    try:
        return socket.gethostbyname(hostname)
    except socket.gaierror:
        pass
    
    # Try with dnspython if available
    try:
        import dns.resolver
        dns_servers = [
            "8.8.8.8",      # Google DNS
            "8.8.4.4",      # Google DNS
            "1.1.1.1",      # Cloudflare DNS
            "1.0.0.1",      # Cloudflare DNS
        ]
        
        for dns_server in dns_servers:
            try:
                resolver = dns.resolver.Resolver()
                resolver.nameservers = [dns_server]
                answers = resolver.resolve(hostname, 'A')
                if answers:
                    return str(answers[0])
            except Exception:
                continue
    except ImportError:
        pass
    
    return None


def create_session_with_retry(proxies: Optional[dict] = None) -> requests.Session:
    """Create requests session with retry strategy."""
    session = requests.Session()
    
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )
    
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    if proxies:
        session.proxies.update(proxies)
    
    return session


def fetch_data_via_api(
    api_key: Optional[str], 
    start_time: int, 
    end_time: int,
    proxies: Optional[dict] = None,
    use_ip: bool = False
) -> Optional[pd.DataFrame]:
    """Fetch data from LunarCrush API v4 using direct HTTP requests."""
    if not REQUESTS_AVAILABLE:
        print("❌ 'requests' package required for API calls")
        return None
    
    if not api_key:
        print("❌ API key is required for API v4 endpoint")
        return None
    
    # API v4 endpoint
    base_url = "https://lunarcrush.com/api4/public/coins/1/time-series/v2"
    
    # Build query parameters
    params = {
        "bucket": "hour",
        "interval": "all",
        "start": start_time,
        "end": end_time,
    }
    
    # Build headers with Bearer token
    headers = {
        "Authorization": f"Bearer {api_key}"
    }
    
    print(f"📡 Fetching data from LunarCrush API v4...")
    print(f"   URL: {base_url}")
    print(f"   Bucket: hour")
    print(f"   Interval: all")
    print(f"   Start: {format_timestamp(start_time)}")
    print(f"   End: {format_timestamp(end_time)}")
    
    # Try to resolve DNS if needed
    if use_ip:
        hostname = "lunarcrush.com"
        ip = resolve_dns_with_fallback(hostname)
        if ip:
            print(f"   Using IP address: {ip}")
            base_url = base_url.replace(hostname, ip)
            # Add Host header for SNI
            headers["Host"] = hostname
        else:
            print("⚠️  Could not resolve DNS, trying direct connection...")
    
    session = create_session_with_retry(proxies)
    max_attempts = 3
    
    for attempt in range(max_attempts):
        try:
            if attempt > 0:
                wait_time = 2 ** attempt
                print(f"   Retry attempt {attempt + 1}/{max_attempts} after {wait_time}s...")
                time.sleep(wait_time)
            
            response = session.get(base_url, params=params, headers=headers, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            # Check response structure
            if not data:
                print("⚠️  Empty response from API")
                return None
            
            if "data" not in data:
                print("⚠️  No 'data' key in API response")
                print(f"   Available keys: {list(data.keys())}")
                return None
            
            if not isinstance(data["data"], list):
                print("⚠️  'data' is not a list in API response")
                return None
            
            if len(data["data"]) == 0:
                print("⚠️  Empty data array in API response")
                return None
            
            print(f"✅ Received {len(data['data'])} data points")
            
            # Convert to DataFrame directly (data is already a list of records)
            df = pd.DataFrame(data["data"])
            
            if len(df) == 0:
                print("⚠️  No records created from API response")
                return None
            
            # Ensure time column exists
            if "time" not in df.columns:
                print("⚠️  No 'time' column in data records")
                return None
            
            return df
            
        except requests.exceptions.ConnectionError as e:
            error_str = str(e).lower()
            if "name resolution" in error_str or "nodename" in error_str or "gaierror" in error_str:
                print(f"❌ DNS resolution failed: {e}")
                if attempt == max_attempts - 1:
                    print("\n💡 Troubleshooting suggestions:")
                    print("   1. Check your internet connection")
                    print("   2. Try using a VPN or proxy (--proxy option)")
                    print("   3. Check if api.lunarcrush.com is accessible in your browser")
                    print("   4. Try using --use-ip flag to resolve DNS manually")
                    print("   5. Check firewall/antivirus settings")
                continue
            else:
                print(f"❌ Connection error: {e}")
                if attempt == max_attempts - 1:
                    return None
                continue
                
        except requests.exceptions.Timeout as e:
            print(f"❌ Request timeout: {e}")
            if attempt == max_attempts - 1:
                return None
            continue
            
        except requests.exceptions.RequestException as e:
            print(f"❌ API request failed: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"   Status code: {e.response.status_code}")
                print(f"   Response: {e.response.text[:200]}")
            if attempt == max_attempts - 1:
                return None
            continue
            
        except Exception as e:
            print(f"❌ Error processing API response: {e}")
            if attempt == max_attempts - 1:
                return None
            continue
    else:
        print("❌ All retry attempts failed")
        return None


def update_data_from_lunarcrush(
    api_key: Optional[str] = None, 
    start_time: Optional[int] = None,
    proxies: Optional[dict] = None,
    use_ip: bool = False
):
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
    df = fetch_data_via_api(api_key, start_time, end_time, proxies=proxies, use_ip=use_ip)
    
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
        help="LunarCrush API key (default: from LUNARCRUSH_API_KEY in .env or env var)"
    )
    parser.add_argument(
        "--start-time",
        type=int,
        help="Start timestamp (default: last record in DB)"
    )
    parser.add_argument(
        "--proxy",
        type=str,
        help="Proxy URL (e.g., http://proxy.example.com:8080 or socks5://proxy.example.com:1080)"
    )
    parser.add_argument(
        "--use-ip",
        action="store_true",
        help="Try to resolve DNS manually and use IP address directly"
    )
    
    args = parser.parse_args()
    
    # Get API key from environment or argument
    api_key = args.api_key or os.getenv("LUNARCRUSH_API_KEY")
    
    # Parse proxy
    proxies = None
    if args.proxy:
        proxies = {
            "http": args.proxy,
            "https": args.proxy
        }
        print(f"🔒 Using proxy: {args.proxy}")
    
    if not api_key:
        print("❌ API key is required for LunarCrush API v4")
        print("   Set LUNARCRUSH_API_KEY in .env file, environment variable, or use --api-key")
        print("   Get your API key from: https://lunarcrush.com/developers/api")
        sys.exit(1)
    
    success = update_data_from_lunarcrush(
        api_key=api_key, 
        start_time=args.start_time,
        proxies=proxies,
        use_ip=args.use_ip
    )
    
    if not success:
        sys.exit(1)
