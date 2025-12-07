"""Test different modeling approaches to find profitable strategy."""

import sys
import argparse
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering import prepare_features, get_feature_columns
from app.feature_engineering_v2 import prepare_features_v2
from app.models.xgboost_model import XGBoostProfitModel
from app.models.direction_model import DirectionModel
from app.training.incremental_trainer import IncrementalTrainer
from app.trading.simulator import PaperTradingSimulator
from app.trading.strategy import TradingStrategy
from app.trading.smart_strategy import SmartTradingStrategy
from app.utils import parse_date_to_timestamp, format_timestamp


def test_approach(
    approach_name: str,
    cutoff_time: int,
    model,
    feature_func,
    initial_balance: float = 1000.0,
    horizon: int = 24,
    retrain_frequency: int = 100,
    profit_threshold: float = 0.01,
    min_confidence: float = 0.005
):
    """Test a specific modeling approach."""
    print(f"\n{'='*80}")
    print(f"Testing approach: {approach_name}")
    print(f"{'='*80}\n")
    
    init_database()
    
    # Load data
    df = get_data()
    df = df.sort_values("time").reset_index(drop=True)
    
    cutoff_idx = df[df["time"] <= cutoff_time].index[-1] if len(df[df["time"] <= cutoff_time]) > 0 else 0
    
    print(f"Cutoff: {format_timestamp(cutoff_time)}")
    print(f"Training: {cutoff_idx + 1} samples, Trading: {len(df) - cutoff_idx - 1} samples\n")
    
    # Prepare features
    df = feature_func(df, include_targets=True, horizon=horizon)
    feature_cols = get_feature_columns(df)
    X_full = df[feature_cols]
    profit_targets = df[["profit_buy", "profit_sell", "profit_hold"]]
    
    # Train initial model
    trainer = IncrementalTrainer(model, horizon=horizon)
    trainer.train_initial(X_full, df, cutoff_idx)
    
    # Initialize simulator and strategy
    simulator = PaperTradingSimulator(initial_usd=initial_balance, fee_rate=0.001)
    
    # Use smart strategy for better results
    if "Smart" in approach_name or "Conservative" in approach_name:
        strategy = SmartTradingStrategy(
            profit_threshold=profit_threshold,
            min_confidence=min_confidence,
            fees=0.001,
            position_size=0.5
        )
    else:
        strategy = TradingStrategy(
            profit_threshold=profit_threshold,
            min_confidence_diff=min_confidence,
            fees=0.001,
            position_size=0.5
        )
    
    # Run trading
    trading_start_idx = cutoff_idx + 1
    trades_count = 0
    
    for idx in range(trading_start_idx, min(trading_start_idx + 500, len(df))):  # Limit to 500 for speed
        current_price = df.iloc[idx]["close"]
        current_time = df.iloc[idx]["time"]
        
        X_current = X_full.iloc[idx:idx+1]
        
        try:
            profit_pred = model.predict_profit(X_current)
        except Exception as e:
            continue
        
        action = strategy.decide_action(profit_pred, current_price, simulator, current_time)
        action_executed = strategy.execute_action(action, current_price, simulator, current_time)
        
        if action_executed and action != "hold":
            trades_count += 1
        
        simulator.record_balance(current_price, current_time)
        
        # Retrain periodically
        if (idx - trading_start_idx) % retrain_frequency == 0 and idx < len(df) - 1:
            trainer.retrain(X_full, df, idx, full_retrain=False)
    
    # Calculate metrics
    final_price = df.iloc[min(trading_start_idx + 500, len(df)) - 1]["close"]
    metrics = simulator.get_metrics(final_price)
    
    print(f"\nResults for {approach_name}:")
    print(f"  ROI: {metrics['roi']:.2f}%")
    print(f"  Profit: ${metrics['total_profit']:.2f}")
    print(f"  Trades: {metrics['total_trades']}")
    print(f"  vs Buy&Hold: ${metrics['vs_buy_hold']:.2f}")
    
    return {
        "approach": approach_name,
        "metrics": metrics,
        "model": model
    }


def test_all_approaches(cutoff_time: int):
    """Test multiple approaches."""
    results = []
    
    # Approach 1: Standard profit-based with original features
    model1 = XGBoostProfitModel(n_estimators=100, max_depth=6)
    result1 = test_approach(
        "Standard Profit (Original Features)",
        cutoff_time,
        model1,
        prepare_features,
        profit_threshold=0.015,
        min_confidence=0.01
    )
    results.append(result1)
    
    # Approach 2: Profit-based with improved features
    model2 = XGBoostProfitModel(n_estimators=100, max_depth=6)
    result2 = test_approach(
        "Profit (Improved Features)",
        cutoff_time,
        model2,
        prepare_features_v2,
        profit_threshold=0.015,
        min_confidence=0.01
    )
    results.append(result2)
    
    # Approach 3: Direction-based model
    model3 = DirectionModel(n_estimators=100, max_depth=6)
    result3 = test_approach(
        "Direction Prediction",
        cutoff_time,
        model3,
        prepare_features_v2,
        profit_threshold=0.015,
        min_confidence=0.01
    )
    results.append(result3)
    
    # Approach 4: Smart strategy with improved features
    model4 = XGBoostProfitModel(n_estimators=150, max_depth=5)
    result4 = test_approach(
        "Smart Strategy (Improved Features)",
        cutoff_time,
        model4,
        prepare_features_v2,
        profit_threshold=0.015,
        min_confidence=0.01,
        retrain_frequency=150
    )
    results.append(result4)
    
    # Approach 5: Very conservative with smart strategy
    model5 = XGBoostProfitModel(n_estimators=200, max_depth=4)
    result5 = test_approach(
        "Smart Conservative (Fewer Trades)",
        cutoff_time,
        model5,
        prepare_features_v2,
        profit_threshold=0.025,
        min_confidence=0.015,
        retrain_frequency=300
    )
    results.append(result5)
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY OF ALL APPROACHES")
    print(f"{'='*80}\n")
    
    summary_data = []
    for r in results:
        m = r["metrics"]
        summary_data.append({
            "Approach": r["approach"],
            "ROI": f"{m['roi']:.2f}%",
            "Profit": f"${m['total_profit']:.2f}",
            "Trades": m["total_trades"],
            "vs Buy&Hold": f"${m['vs_buy_hold']:.2f}",
            "Sharpe": f"{m['sharpe_ratio']:.2f}"
        })
    
    df_summary = pd.DataFrame(summary_data)
    print(df_summary.to_string(index=False))
    
    # Find best approach
    best = max(results, key=lambda x: x["metrics"]["total_profit"])
    print(f"\nBest approach: {best['approach']}")
    print(f"  ROI: {best['metrics']['roi']:.2f}%")
    print(f"  Profit: ${best['metrics']['total_profit']:.2f}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test different modeling approaches")
    parser.add_argument("--cutoff-time", type=str, required=True)
    
    args = parser.parse_args()
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    
    test_all_approaches(cutoff_timestamp)
