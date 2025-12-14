"""Script to load all JSON data files into database in correct order."""

import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import init_database, save_data, get_data_count, get_engine
from app.data_loader import load_json_to_dataframe, validate_data
from sqlalchemy import text
import pandas as pd


def clear_database() -> None:
    """Clear existing database data."""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("DROP TABLE IF EXISTS btc_data"))
        conn.commit()
    print("✅ Database cleared")


def get_file_timestamp_range(json_file: Path) -> tuple[int, int]:
    """Get timestamp range from JSON file."""
    import json
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if "data" not in data or len(data["data"]) == 0:
        return (0, 0)
    
    times = [record.get("time") for record in data["data"] if record.get("time")]
    if not times:
        return (0, 0)
    
    return (min(times), max(times))


def load_all_json_files(data_dir: Path) -> None:
    """Load all JSON files from data directory in chronological order."""
    print(f"📂 Loading data from: {data_dir}")
    
    # Find all JSON files
    json_files = sorted(data_dir.glob("lunar_coin*.json"))
    
    if not json_files:
        raise ValueError(f"No JSON files found in {data_dir}")
    
    print(f"Found {len(json_files)} JSON files")
    
    # Get timestamp ranges for each file to sort them
    file_ranges = []
    for json_file in json_files:
        start_time, end_time = get_file_timestamp_range(json_file)
        if start_time > 0:
            file_ranges.append((start_time, json_file))
            print(f"  {json_file.name}: {start_time} to {end_time}")
    
    # Sort by start time (earliest first)
    file_ranges.sort(key=lambda x: x[0])
    
    print(f"\n📋 Loading order:")
    for i, (start_time, json_file) in enumerate(file_ranges, 1):
        print(f"  {i}. {json_file.name} (starts at {start_time})")
    
    # Initialize database
    init_database()
    
    # Clear existing data
    clear_database()
    
    # Load and combine all dataframes
    all_dataframes = []
    
    for start_time, json_file in file_ranges:
        print(f"\n📥 Loading {json_file.name}...")
        try:
            df = load_json_to_dataframe(json_file)
            print(f"  ✅ Loaded {len(df)} records")
            all_dataframes.append(df)
        except Exception as e:
            print(f"  ❌ Error loading {json_file.name}: {e}")
            raise
    
    if not all_dataframes:
        raise ValueError("No valid data loaded from files")
    
    # Combine all dataframes
    print(f"\n🔄 Combining {len(all_dataframes)} dataframes...")
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"  Total records before validation: {len(combined_df)}")
    
    # Final validation and deduplication
    print(f"🔍 Validating and cleaning data...")
    combined_df = validate_data(combined_df)
    print(f"  ✅ Validated {len(combined_df)} records")
    
    # Save to database
    print(f"\n💾 Saving to database...")
    save_data(combined_df, if_exists="replace")
    
    # Show summary
    total_records = get_data_count()
    print(f"\n📊 Load Summary:")
    print(f"   Total records: {total_records:,}")
    if len(combined_df) > 0:
        min_time = int(combined_df['time'].min())
        max_time = int(combined_df['time'].max())
        min_date = datetime.fromtimestamp(min_time).strftime("%Y-%m-%d %H:%M:%S")
        max_date = datetime.fromtimestamp(max_time).strftime("%Y-%m-%d %H:%M:%S")
        print(f"   Time range: {min_time} to {max_time}")
        print(f"   Date range: {min_date} to {max_date}")
        if 'close' in combined_df.columns:
            print(f"   Price range: ${combined_df['close'].min():,.2f} - ${combined_df['close'].max():,.2f}")
    
    print("✅ All data loaded successfully!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Load all JSON data files into database")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to data directory (default: data/raw)"
    )
    
    args = parser.parse_args()
    
    # Determine data directory
    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = Path(__file__).parent.parent / "data" / "raw"
    
    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        sys.exit(1)
    
    load_all_json_files(data_dir)
