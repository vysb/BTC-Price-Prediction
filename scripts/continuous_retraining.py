"""Continuous retraining script for automatic model updates."""

import sys
import argparse
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, get_data_count, init_database
from app.data_loader import load_all_data_to_db
from scripts.train_model import train_model
from scripts.evaluate_trading import run_incremental_trading


def check_for_new_data(last_count: int) -> bool:
    """Check if new data has been added to database."""
    current_count = get_data_count()
    return current_count > last_count


def continuous_retraining(
    model_path: str,
    check_interval: int = 3600,
    model_type: str = "xgboost",
    initial_balance: float = 1000.0
):
    """Continuously monitor for new data and retrain model."""
    print("Starting continuous retraining service...")
    print(f"Check interval: {check_interval} seconds")
    print(f"Model type: {model_type}")
    print(f"Model path: {model_path}")
    
    init_database()
    last_data_count = get_data_count()
    print(f"Initial data count: {last_data_count}")
    
    iteration = 0
    
    try:
        while True:
            iteration += 1
            print(f"\n[{datetime.now()}] Iteration {iteration}: Checking for new data...")
            
            # Check for new CSV files and load them
            try:
                load_all_data_to_db()
            except Exception as e:
                print(f"Error loading data: {e}")
            
            current_count = get_data_count()
            
            if current_count > last_data_count:
                new_records = current_count - last_data_count
                print(f"Found {new_records} new records!")
                
                # Get latest timestamp
                df = get_data()
                if len(df) > 0:
                    latest_time = df["time"].max()
                    cutoff_time = latest_time - (24 * 3600)  # 24 hours before latest
                    
                    print(f"Latest timestamp: {latest_time}")
                    print(f"Cutoff timestamp: {cutoff_time}")
                    
                    # Retrain model
                    try:
                        print("Retraining model...")
                        model = train_model(
                            cutoff_time=int(cutoff_time),
                            model_type=model_type,
                            save_path=model_path
                        )
                        print("Model retrained successfully!")
                        
                        # Update last count
                        last_data_count = current_count
                        
                    except Exception as e:
                        print(f"Error retraining model: {e}")
                else:
                    print("No data available for training")
            else:
                print("No new data found")
            
            # Wait before next check
            print(f"Waiting {check_interval} seconds before next check...")
            time.sleep(check_interval)
            
    except KeyboardInterrupt:
        print("\nStopping continuous retraining service...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Continuous model retraining")
    parser.add_argument("--model-path", type=str, required=True, help="Path to save/load model")
    parser.add_argument("--check-interval", type=int, default=3600, help="Check interval in seconds")
    parser.add_argument("--model-type", type=str, default="xgboost", choices=["xgboost", "lstm", "ensemble"])
    parser.add_argument("--initial-balance", type=float, default=1000.0, help="Initial balance for testing")
    
    args = parser.parse_args()
    
    continuous_retraining(
        model_path=args.model_path,
        check_interval=args.check_interval,
        model_type=args.model_type,
        initial_balance=args.initial_balance
    )
