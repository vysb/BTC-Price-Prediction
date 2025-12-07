"""Test profitable approach on multiple time periods."""

import sys
import argparse
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering_v2 import prepare_features_v2
from app.feature_engineering import get_feature_columns
from app.models.xgboost_model import XGBoostProfitModel
from app.training.incremental_trainer import IncrementalTrainer
from app.trading.simulator import PaperTradingSimulator
from app.trading.smart_strategy import SmartTradingStrategy
from app.utils import parse_date_to_timestamp, format_timestamp


def test_period(
    start_time: int,
    end_time: int,
    model_params: dict = None,
    strategy_params: dict = None
):
    """Test on a specific time period."""
    if model_params is None:
        model_params = {"n_estimators": 150, "max_depth": 5}
    if strategy_params is None:
            strategy_params = {
                "profit_threshold": 0.02,  # Higher threshold for fewer, better trades
                "min_confidence": 0.015,   # Higher confidence requirement
                "position_size": 0.5
            }
    
    init_database()
    
    # Load data for period
    df = get_data(start_time=start_time, end_time=end_time)
    df = df.sort_values("time").reset_index(drop=True)
    
    if len(df) < 1000:
        return None
    
    # Use 70% for training, 30% for trading
    cutoff_idx = int(len(df) * 0.7)
    cutoff_time = df.iloc[cutoff_idx]["time"]
    
    print(f"\nPeriod: {format_timestamp(start_time)} to {format_timestamp(end_time)}")
    print(f"Total: {len(df)} samples, Training: {cutoff_idx}, Trading: {len(df) - cutoff_idx}")
    
    # Prepare features
    df = prepare_features_v2(df, include_targets=True, horizon=24)
    feature_cols = get_feature_columns(df)
    X_full = df[feature_cols]
    
    # Create and train model
    model = XGBoostProfitModel(**model_params)
    trainer = IncrementalTrainer(model, horizon=24)
    trainer.train_initial(X_full, df, cutoff_idx)
    
    # Initialize simulator and strategy
    simulator = PaperTradingSimulator(initial_usd=1000.0, fee_rate=0.001)
    strategy = SmartTradingStrategy(**strategy_params)
    
    # Trade
    trading_start = cutoff_idx + 1
    for idx in range(trading_start, len(df)):
        current_price = df.iloc[idx]["close"]
        current_time = df.iloc[idx]["time"]
        
        X_current = X_full.iloc[idx:idx+1]
        
        try:
            profit_pred = model.predict_profit(X_current)
        except:
            continue
        
        action = strategy.decide_action(profit_pred, current_price, simulator, current_time)
        strategy.execute_action(action, current_price, simulator, current_time)
        simulator.record_balance(current_price, current_time)
        
        # Retrain every 100 periods
        if (idx - trading_start) % 100 == 0 and idx < len(df) - 1:
            trainer.retrain(X_full, df, idx, full_retrain=False)
    
    # Calculate metrics
    final_price = df.iloc[-1]["close"]
    metrics = simulator.get_metrics(final_price)
    
    print(f"Results: ROI={metrics['roi']:.2f}%, Profit=${metrics['total_profit']:.2f}, "
          f"Trades={metrics['total_trades']}, vs Buy&Hold=${metrics['vs_buy_hold']:.2f}")
    
    return {
        "start_time": start_time,
        "end_time": end_time,
        "metrics": metrics
    }


def test_multiple_periods():
    """Test on multiple periods."""
    init_database()
    df = get_data()
    df = df.sort_values("time").reset_index(drop=True)
    
    # Split into 5 periods
    n_periods = 5
    time_range = df["time"].max() - df["time"].min()
    period_length = time_range // n_periods
    
    results = []
    
    for i in range(n_periods):
        start_time = int(df["time"].min() + i * period_length)
        end_time = int(start_time + period_length)
        
        result = test_period(
            start_time,
            end_time,
            model_params={"n_estimators": 150, "max_depth": 5},
            strategy_params={
                "profit_threshold": 0.015,
                "min_confidence": 0.01,
                "position_size": 0.5
            }
        )
        
        if result:
            results.append(result)
    
    # Summary
    if results:
        print(f"\n{'='*80}")
        print("FINAL SUMMARY - BEST PARAMETER SET")
        print(f"{'='*80}\n")
        
        # Find best parameter set
        best = max(results, key=lambda x: x["total_profit"])
        
        print(f"Best parameters: {best['params']}")
        print(f"Profitable periods: {best['profitable_periods']}/{len(best['period_results'])}")
        print(f"Average ROI: {best['avg_roi']:.2f}%")
        print(f"Total Profit: ${best['total_profit']:.2f}")
        print(f"Total vs Buy&Hold: ${best['total_vs_bh']:.2f}")
        
        print("\nPeriod details for best params:")
        for i, r in enumerate(best['period_results'], 1):
            m = r["metrics"]
            print(f"  Period {i}: ROI={m['roi']:.2f}%, Profit=${m['total_profit']:.2f}, "
                  f"Trades={m['total_trades']}, vs BH=${m['vs_buy_hold']:.2f}")
        
        # Show all parameter sets
        print(f"\n{'='*80}")
        print("COMPARISON OF ALL PARAMETER SETS")
        print(f"{'='*80}\n")
        for r in results:
            print(f"Params {r['params']}: ROI={r['avg_roi']:.2f}%, "
                  f"Profit=${r['total_profit']:.2f}, vs BH=${r['total_vs_bh']:.2f}, "
                  f"Profitable={r['profitable_periods']}/{len(r['period_results'])}")
    
    return results


if __name__ == "__main__":
    test_multiple_periods()
