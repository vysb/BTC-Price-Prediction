"""Test trading on selected time periods."""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering import prepare_features, get_feature_columns
from app.models.xgboost_model import XGBoostProfitModel
from app.models.ensemble_model import EnsembleModel
from scripts.evaluate_trading import run_incremental_trading
from app.utils import parse_date_to_timestamp


def test_on_periods(
    periods: list,
    model_type: str = "xgboost",
    initial_balance: float = 1000.0,
    horizon: int = 24
):
    """Test model on multiple time periods."""
    init_database()
    
    # Load data to get time range
    df = get_data()
    df = df.sort_values("time")
    
    print(f"Total data range: {df['time'].min()} to {df['time'].max()}")
    print(f"Testing on {len(periods)} periods\n")
    
    results = []
    
    for i, (start_time, end_time) in enumerate(periods):
        print(f"\n{'='*60}")
        print(f"Period {i+1}/{len(periods)}: {start_time} to {end_time}")
        print(f"{'='*60}")
        
        # Use start_time as cutoff
        try:
            result = run_incremental_trading(
                cutoff_time=start_time,
                model_type=model_type,
                initial_balance=initial_balance,
                horizon=horizon,
                retrain_frequency=24,  # Retrain daily
                full_retrain=False
            )
            
            metrics = result["metrics"]
            metrics["period"] = i + 1
            metrics["start_time"] = start_time
            metrics["end_time"] = end_time
            results.append(metrics)
            
        except Exception as e:
            print(f"Error testing period {i+1}: {e}")
            continue
    
    # Summary statistics
    if results:
        results_df = pd.DataFrame(results)
        
        print(f"\n{'='*60}")
        print("SUMMARY STATISTICS")
        print(f"{'='*60}")
        print(f"\nAverage ROI: {results_df['roi'].mean():.2f}%")
        print(f"Median ROI: {results_df['roi'].median():.2f}%")
        print(f"Std ROI: {results_df['roi'].std():.2f}%")
        print(f"\nAverage Profit: ${results_df['total_profit'].mean():.2f}")
        print(f"Total Profit: ${results_df['total_profit'].sum():.2f}")
        print(f"\nAverage Sharpe: {results_df['sharpe_ratio'].mean():.4f}")
        print(f"\nAverage vs Buy&Hold: ${results_df['vs_buy_hold'].mean():.2f}")
        
        print(f"\n{'='*60}")
        print("PERIOD DETAILS")
        print(f"{'='*60}")
        print(results_df[["period", "roi", "total_profit", "sharpe_ratio", "vs_buy_hold"]].to_string())
        
        return results_df
    
    return pd.DataFrame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test trading on selected periods")
    parser.add_argument("--model-type", type=str, default="xgboost", choices=["xgboost", "ensemble"])
    parser.add_argument("--initial-balance", type=float, default=1000.0)
    parser.add_argument("--horizon", type=int, default=24)
    
    args = parser.parse_args()
    
    # Get data to define test periods
    init_database()
    df = get_data()
    df = df.sort_values("time")
    
    # Define test periods (split data into 5 equal parts)
    n_periods = 5
    time_range = df["time"].max() - df["time"].min()
    period_length = time_range // n_periods
    
    periods = []
    for i in range(n_periods):
        start_time = int(df["time"].min() + i * period_length)
        end_time = int(start_time + period_length)
        periods.append((start_time, end_time))
    
    print(f"Testing on {n_periods} periods")
    test_on_periods(
        periods=periods,
        model_type=args.model_type,
        initial_balance=args.initial_balance,
        horizon=args.horizon
    )
