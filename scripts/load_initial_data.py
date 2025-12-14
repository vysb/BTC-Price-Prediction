"""Script to load initial data from JSON file into database."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import init_database, save_data, get_data_count, get_engine
from app.data_loader import load_json_to_dataframe, validate_data
from sqlalchemy import text


def clear_database() -> None:
    """Clear existing database data."""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("DROP TABLE IF EXISTS btc_data"))
        conn.commit()
    print("✅ Database cleared")


def load_initial_data(json_file: Path) -> None:
    """Load initial data from JSON file."""
    print(f"📂 Loading data from: {json_file}")
    
    # Initialize database
    init_database()
    
    # Clear existing data
    clear_database()
    
    # Load JSON file
    try:
        df = load_json_to_dataframe(json_file)
        print(f"✅ Loaded {len(df)} records from JSON")
    except Exception as e:
        print(f"❌ Error loading JSON file: {e}")
        raise
    
    # Validate data
    print("🔍 Validating data...")
    df = validate_data(df)
    print(f"✅ Validated {len(df)} records")
    
    # Save to database
    print("💾 Saving to database...")
    save_data(df, if_exists="replace")
    
    # Show summary
    total_records = get_data_count()
    print(f"\n📊 Load Summary:")
    print(f"   Total records: {total_records}")
    if len(df) > 0:
        print(f"   Time range: {df['time'].min()} to {df['time'].max()}")
        if 'close' in df.columns:
            print(f"   Price range: ${df['close'].min():,.2f} - ${df['close'].max():,.2f}")
    
    print("✅ Initial data load completed!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Load initial data from JSON file")
    parser.add_argument(
        "--json-file",
        type=str,
        default=None,
        help="Path to JSON file (default: data/raw/lunar_coins_series.json)"
    )
    
    args = parser.parse_args()
    
    # Determine JSON file path
    if args.json_file:
        json_file = Path(args.json_file)
    else:
        json_file = Path(__file__).parent.parent / "data" / "raw" / "lunar_coins_series.json"
    
    if not json_file.exists():
        print(f"❌ JSON file not found: {json_file}")
        sys.exit(1)
    
    load_initial_data(json_file)
