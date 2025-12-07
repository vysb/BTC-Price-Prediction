"""Test different strategy parameters to find optimal settings."""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.evaluate_trading import run_incremental_trading
from app.utils import parse_date_to_timestamp


def test_strategy_params(
    cutoff_time: int,
    param_combinations: list
):
    """Test multiple parameter combinations."""
    results = []
    
    for i, params in enumerate(param_combinations):
        print(f"\n{'='*80}")
        print(f"Test {i+1}/{len(param_combinations)}: {params}")
        print(f"{'='*80}\n")
        
        try:
            result = run_incremental_trading(
                cutoff_time=cutoff_time,
                model_type=params.get("model_type", "xgboost"),
                initial_balance=1000.0,
                horizon=params.get("horizon", 24),
                retrain_frequency=params.get("retrain_frequency", 100),
                full_retrain=params.get("full_retrain", False),
                profit_threshold=params.get("profit_threshold", 0.01),
                min_confidence=params.get("min_confidence", 0.005)
            )
            
            metrics = result["metrics"]
            metrics["params"] = str(params)
            results.append(metrics)
            
            print(f"\nResult: ROI={metrics['roi']:.2f}%, Profit=${metrics['total_profit']:.2f}, "
                  f"Trades={metrics['total_trades']}, vs Buy&Hold=${metrics['vs_buy_hold']:.2f}")
            
        except Exception as e:
            print(f"Error: {e}")
            continue
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    
    if results:
        import pandas as pd
        df = pd.DataFrame(results)
        
        print("\nBest by ROI:")
        print(df.nlargest(3, "roi")[["params", "roi", "total_profit", "total_trades", "vs_buy_hold"]].to_string())
        
        print("\nBest by vs Buy&Hold:")
        print(df.nlargest(3, "vs_buy_hold")[["params", "roi", "total_profit", "total_trades", "vs_buy_hold"]].to_string())
        
        print(f"\nAverage ROI: {df['roi'].mean():.2f}%")
        print(f"Average vs Buy&Hold: ${df['vs_buy_hold'].mean():.2f}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test different strategy parameters")
    parser.add_argument("--cutoff-time", type=str, required=True)
    
    args = parser.parse_args()
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    
    # Test different parameter combinations
    param_combinations = [
        # Conservative
        {"profit_threshold": 0.015, "min_confidence": 0.01, "horizon": 48, "retrain_frequency": 200},
        # Moderate
        {"profit_threshold": 0.01, "min_confidence": 0.005, "horizon": 24, "retrain_frequency": 100},
        # Aggressive (but still safe)
        {"profit_threshold": 0.005, "min_confidence": 0.003, "horizon": 24, "retrain_frequency": 50},
        # Very conservative
        {"profit_threshold": 0.02, "min_confidence": 0.015, "horizon": 72, "retrain_frequency": 300},
    ]
    
    test_strategy_params(cutoff_timestamp, param_combinations)
