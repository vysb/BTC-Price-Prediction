"""Script to load CSV files into SQLite database."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.data_loader import load_all_data_to_db


if __name__ == "__main__":
    print("Loading CSV files into database...")
    load_all_data_to_db()
    print("Data loading completed!")
