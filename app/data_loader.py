"""Load CSV files into SQLite database."""

import pandas as pd
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

from app.database import init_database, save_data, get_data, get_data_count


def load_csv_files(data_dir: Path) -> List[Path]:
    """Find all CSV files in data directory."""
    csv_files = sorted(data_dir.glob("*.csv"))
    return csv_files


def load_csv_to_dataframe(file_path: Path) -> pd.DataFrame:
    """Load single CSV file to DataFrame."""
    df = pd.read_csv(file_path)
    
    # Remove first column if it's an index
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.iloc[:, 1:]
    
    # Ensure time column exists
    if "time" not in df.columns:
        raise ValueError(f"CSV file {file_path} does not have 'time' column")
    
    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean data."""
    # Remove duplicates based on time
    df = df.drop_duplicates(subset=["time"], keep="last")
    
    # Sort by time
    df = df.sort_values("time").reset_index(drop=True)
    
    # Ensure time is integer
    df["time"] = df["time"].astype(int)
    
    # Fill NaN values with forward fill, then backward fill
    df = df.ffill().bfill()
    
    # Drop rows where essential columns are still NaN
    essential_cols = ["time", "close"]
    df = df.dropna(subset=essential_cols)
    
    return df


def load_all_data_to_db(data_dir: Optional[Path] = None) -> None:
    """Load all CSV files from data directory to database."""
    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "data" / "raw"
    
    # Initialize database
    init_database()
    
    # Find all CSV files
    csv_files = load_csv_files(data_dir)
    
    if not csv_files:
        raise ValueError(f"No CSV files found in {data_dir}")
    
    print(f"Found {len(csv_files)} CSV files")
    
    # Load and combine all data
    all_dataframes = []
    
    for csv_file in tqdm(csv_files, desc="Loading CSV files"):
        try:
            df = load_csv_to_dataframe(csv_file)
            df = validate_data(df)
            all_dataframes.append(df)
            print(f"Loaded {len(df)} rows from {csv_file.name}")
        except Exception as e:
            print(f"Error loading {csv_file.name}: {e}")
            continue
    
    if not all_dataframes:
        raise ValueError("No valid data loaded from CSV files")
    
    # Combine all dataframes
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    
    # Final validation and deduplication
    combined_df = validate_data(combined_df)
    
    print(f"Total rows after combining: {len(combined_df)}")
    
    # Save to database (replace existing data)
    save_data(combined_df, if_exists="replace")
    
    print(f"Data saved to database. Total records: {get_data_count()}")


if __name__ == "__main__":
    load_all_data_to_db()
