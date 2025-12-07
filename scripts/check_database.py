"""Script to check database status and find missing data."""

import sys
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, get_data_count, get_engine
from app.utils import format_timestamp
from sqlalchemy import text


def check_database_status():
    """Check database status and show data range."""
    print("=" * 60)
    print("Database Status Check")
    print("=" * 60)
    
    # Get total count
    total_count = get_data_count()
    print(f"\nTotal records in database: {total_count:,}")
    
    if total_count == 0:
        print("\n⚠️  Database is empty!")
        return
    
    # Get first and last records
    engine = get_engine()
    with engine.connect() as conn:
        # First record
        result = conn.execute(text("SELECT time, close FROM btc_data ORDER BY time ASC LIMIT 1"))
        first = result.fetchone()
        
        # Last record
        result = conn.execute(text("SELECT time, close FROM btc_data ORDER BY time DESC LIMIT 1"))
        last = result.fetchone()
    
    if first and last:
        first_time, first_close = first
        last_time, last_close = last
        
        print(f"\nFirst record:")
        print(f"  Time: {first_time} ({format_timestamp(first_time)})")
        print(f"  Close: ${first_close:,.2f}")
        
        print(f"\nLast record:")
        print(f"  Time: {last_time} ({format_timestamp(last_time)})")
        print(f"  Close: ${last_close:,.2f}")
        
        # Calculate missing data
        now = int(datetime.now(timezone.utc).timestamp())
        hours_missing = (now - last_time) / 3600
        days_missing = hours_missing / 24
        
        print(f"\n📊 Data Status:")
        print(f"  Last data: {format_timestamp(last_time)}")
        print(f"  Current time: {format_timestamp(now)}")
        print(f"  Missing: ~{int(hours_missing)} hours (~{days_missing:.1f} days)")
        
        # Check for gaps in 2025
        print(f"\n🔍 Checking for gaps in 2025...")
        start_2025 = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())
        end_2025 = int(datetime(2025, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())
        
        with engine.connect() as conn:
            result = conn.execute(
                text("SELECT COUNT(*) FROM btc_data WHERE time >= :start AND time <= :end"),
                {"start": start_2025, "end": end_2025}
            )
            count_2025 = result.scalar() or 0
        
        expected_hours_2025 = (end_2025 - start_2025) / 3600
        print(f"  Records in 2025: {count_2025:,}")
        print(f"  Expected records: ~{int(expected_hours_2025):,} (hourly data)")
        
        if count_2025 < expected_hours_2025 * 0.9:
            print(f"  ⚠️  Missing data detected in 2025!")
    
    # Get column count
    with engine.connect() as conn:
        result = conn.execute(text("PRAGMA table_info(btc_data)"))
        columns = result.fetchall()
        print(f"\n📋 Database schema:")
        print(f"  Total columns: {len(columns)}")
        print(f"  Key columns: time, close, volume, market_cap, social_score, etc.")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    check_database_status()
