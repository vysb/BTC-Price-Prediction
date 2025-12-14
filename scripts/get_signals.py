"""Script to get trading signals from evaluation results."""

import sys
import argparse
import json
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.trading.signals import (
    get_all_signals,
    get_signals_dataframe,
    print_signals_summary,
    export_signals_csv,
    export_signals_json
)


def load_simulator_from_pickle(pickle_path: str):
    """Load simulator from pickle file (if saved)."""
    import pickle
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)
        return data.get('simulator')


def main():
    parser = argparse.ArgumentParser(description="Get trading signals from evaluation")
    parser.add_argument(
        "--format",
        type=str,
        choices=["summary", "json", "csv", "all"],
        default="summary",
        help="Output format (default: summary)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/trading_signals",
        help="Output file path (default: data/trading_signals)"
    )
    parser.add_argument(
        "--from-pickle",
        type=str,
        help="Load simulator from pickle file"
    )
    
    args = parser.parse_args()
    
    # For now, this script expects signals to be exported during evaluation
    # In future, can load from saved state
    if args.from_pickle:
        simulator = load_simulator_from_pickle(args.from_pickle)
        if simulator is None:
            print("❌ Could not load simulator from pickle file")
            sys.exit(1)
    else:
        print("⚠️  No simulator provided. Run evaluate_trading.py with --export-signals first.")
        print("   Or use --from-pickle to load from saved state.")
        sys.exit(1)
    
    if args.format in ["summary", "all"]:
        print_signals_summary(simulator)
    
    if args.format in ["json", "all"]:
        export_signals_json(simulator, f"{args.output}.json")
    
    if args.format in ["csv", "all"]:
        export_signals_csv(simulator, f"{args.output}.csv")


if __name__ == "__main__":
    main()
