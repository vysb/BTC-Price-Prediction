"""Script to compare profit-based vs direction-based approaches."""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering import get_feature_columns
from app.feature_engineering_v2 import prepare_features_v2
from app.models.xgboost_model import XGBoostProfitModel
from app.models.lightgbm_model import LightGBMProfitModel
from app.models.catboost_model import CatBoostProfitModel
from app.models.random_forest_model import RandomForestProfitModel
from app.models.direction_model import DirectionModel
from app.models.ensemble_model import EnsembleModel
from app.trading.simulator import PaperTradingSimulator
from app.trading.smart_strategy import SmartTradingStrategy
from app.training.evaluator import evaluate_model_profit
from app.utils import parse_date_to_timestamp, format_timestamp


def compare_approaches(
    cutoff_time: int,
    horizon: int = 24,
    initial_balance: float = 1000.0,
    profit_threshold: float = 0.015,
    min_confidence: float = 0.01,
    position_size: float = 0.5
):
    """Compare profit-based and direction-based approaches."""
    # Initialize database
    init_database()
    
    # Load all data
    print("Loading data...")
    df_full = get_data()
    df_full = df_full.sort_values("time").reset_index(drop=True)
    
    # Find cutoff index
    cutoff_idx = df_full[df_full["time"] <= cutoff_time].index[-1] if len(df_full[df_full["time"] <= cutoff_time]) > 0 else 0
    
    print(f"Cutoff time: {cutoff_time} ({format_timestamp(cutoff_time)})")
    print(f"Training data: {cutoff_idx + 1}")
    print(f"Trading data: {len(df_full) - cutoff_idx - 1}")
    
    # Prepare features for profit approach
    print("\n=== Preparing features for profit approach ===")
    df_profit = prepare_features_v2(
        df_full.copy(),
        include_targets=False,
        target_type="profit",
        horizon=horizon
    )
    feature_cols_profit = get_feature_columns(df_profit)
    X_profit = df_profit[feature_cols_profit]
    
    # Prepare features for direction approach
    print("=== Preparing features for direction approach ===")
    df_direction = prepare_features_v2(
        df_full.copy(),
        include_targets=False,
        target_type="direction",
        horizon=horizon
    )
    feature_cols_direction = get_feature_columns(df_direction)
    X_direction = df_direction[feature_cols_direction]
    
    # Ensure same features (use intersection)
    common_features = list(set(feature_cols_profit) & set(feature_cols_direction))
    X_profit = X_profit[common_features]
    X_direction = X_direction[common_features]
    
    print(f"Common features: {len(common_features)}")
    
    # Split data
    X_train_profit = X_profit.iloc[:cutoff_idx+1]
    X_test_profit = X_profit.iloc[cutoff_idx+1:]
    
    X_train_direction = X_direction.iloc[:cutoff_idx+1]
    X_test_direction = X_direction.iloc[cutoff_idx+1:]
    
    # Prepare targets for training
    df_train_profit = prepare_features_v2(
        df_full.iloc[:cutoff_idx+1].copy(),
        include_targets=True,
        target_type="profit",
        horizon=horizon
    )
    profit_targets_train = df_train_profit[["profit_buy", "profit_sell", "profit_hold"]]
    
    df_train_direction = prepare_features_v2(
        df_full.iloc[:cutoff_idx+1].copy(),
        include_targets=True,
        target_type="direction",
        horizon=horizon
    )
    direction_targets_train = df_train_direction[["profit_buy", "profit_sell", "profit_hold"]]
    
    # Align X_train_direction with direction_targets_train by index
    common_index = X_train_direction.index.intersection(direction_targets_train.index)
    X_train_direction = X_train_direction.loc[common_index]
    direction_targets_train = direction_targets_train.loc[common_index]
    
    # Train profit-based ensemble
    print("\n=== Training profit-based ensemble ===")
    profit_models = [
        XGBoostProfitModel(n_estimators=100, max_depth=6),
        LightGBMProfitModel(n_estimators=100, max_depth=6),
        CatBoostProfitModel(n_estimators=100, max_depth=6),
        RandomForestProfitModel(n_estimators=100, max_depth=10)
    ]
    profit_ensemble = EnsembleModel(
        models=profit_models,
        method="weighted",
        use_diversity_selection=True
    )
    profit_ensemble.train(
        X_train_profit,
        profit_targets=profit_targets_train,
        validation_split=0.2
    )
    
    # Train direction-based model
    print("\n=== Training direction-based model ===")
    direction_model = DirectionModel(
        n_estimators=100,
        max_depth=6,
        direction_threshold=0.01,
        confidence_threshold=0.5
    )
    direction_model.train(
        X_train_direction,
        profit_targets=direction_targets_train,
        validation_split=0.2
    )
    
    # Run trading simulations
    print("\n=== Running trading simulations ===")
    
    results = {}
    
    for approach_name, model, X_test, df_test in [
        ("profit", profit_ensemble, X_test_profit, df_profit.iloc[cutoff_idx+1:]),
        ("direction", direction_model, X_test_direction, df_direction.iloc[cutoff_idx+1:])
    ]:
        print(f"\n--- Testing {approach_name} approach ---")
        
        simulator = PaperTradingSimulator(initial_usd=initial_balance, fee_rate=0.001)
        strategy = SmartTradingStrategy(
            profit_threshold=profit_threshold,
            min_confidence=min_confidence,
            fees=0.001,
            position_size=position_size
        )
        
        trades_count = 0
        for idx in range(len(X_test)):
            current_price = df_test.iloc[idx]["close"]
            current_time = df_test.iloc[idx]["time"]
            
            # Get features
            X_current = X_test.iloc[idx:idx+1]
            
            # Predict
            try:
                profit_pred = model.predict_profit(X_current)
            except Exception as e:
                print(f"Prediction error: {e}")
                # Still record balance even if prediction fails
                simulator.record_balance(current_price, current_time)
                continue
            
            # Decide action
            action = strategy.decide_action(
                profit_pred,
                current_price,
                simulator,
                current_time
            )
            
            # Execute action
            strategy.execute_action(
                action,
                current_price,
                simulator,
                current_time,
                profit_predictions=profit_pred
            )
            
            # Record balance (always record, even if no trade)
            simulator.record_balance(current_price, current_time)
            
            if action != "hold":
                trades_count += 1
        
        # Calculate metrics
        final_price = df_test.iloc[-1]["close"]
        metrics = simulator.get_metrics(final_price)
        
        # Handle case when no trades were executed (empty balance_history)
        if not metrics:
            final_value = simulator.get_total_value(final_price)
            initial_value = initial_balance
            total_profit = final_value - initial_value
            roi = (total_profit / initial_value) * 100 if initial_value > 0 else 0
            metrics = {
                "initial_value": initial_value,
                "final_value": final_value,
                "total_profit": total_profit,
                "roi": roi,
                "sharpe_ratio": 0.0,
                "max_drawdown": 0.0,
                "total_trades": 0,
                "win_rate": 0.0,
                "buy_hold_profit": 0.0,
                "buy_hold_roi": 0.0,
                "vs_buy_hold": 0.0
            }
        
        results[approach_name] = {
            "metrics": metrics,
            "trades": trades_count,
            "model": model
        }
        
        print(f"Trades executed: {trades_count}")
        print(f"Final value: ${metrics['final_value']:.2f}")
        print(f"ROI: {metrics['roi']:.2f}%")
        print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.4f}")
        print(f"Win Rate: {metrics['win_rate']:.2f}%")
    
    # Compare results
    print("\n" + "="*60)
    print("COMPARISON RESULTS")
    print("="*60)
    
    profit_metrics = results["profit"]["metrics"]
    direction_metrics = results["direction"]["metrics"]
    
    print(f"\nProfit Approach:")
    print(f"  Final Value: ${profit_metrics['final_value']:.2f}")
    print(f"  ROI: {profit_metrics['roi']:.2f}%")
    print(f"  Sharpe Ratio: {profit_metrics['sharpe_ratio']:.4f}")
    print(f"  Max Drawdown: {profit_metrics['max_drawdown']:.2%}")
    print(f"  Win Rate: {profit_metrics['win_rate']:.2f}%")
    print(f"  Total Trades: {results['profit']['trades']}")
    
    print(f"\nDirection Approach:")
    print(f"  Final Value: ${direction_metrics['final_value']:.2f}")
    print(f"  ROI: {direction_metrics['roi']:.2f}%")
    print(f"  Sharpe Ratio: {direction_metrics['sharpe_ratio']:.4f}")
    print(f"  Max Drawdown: {direction_metrics['max_drawdown']:.2%}")
    print(f"  Win Rate: {direction_metrics['win_rate']:.2f}%")
    print(f"  Total Trades: {results['direction']['trades']}")
    
    print(f"\nDifference:")
    roi_diff = direction_metrics['roi'] - profit_metrics['roi']
    value_diff = direction_metrics['final_value'] - profit_metrics['final_value']
    print(f"  ROI Difference: {roi_diff:+.2f}%")
    print(f"  Value Difference: ${value_diff:+.2f}")
    
    if roi_diff > 0:
        print(f"\n✓ Direction approach performed better by {roi_diff:.2f}% ROI")
    elif roi_diff < 0:
        print(f"\n✓ Profit approach performed better by {abs(roi_diff):.2f}% ROI")
    else:
        print(f"\n= Both approaches performed equally")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare profit vs direction approaches")
    parser.add_argument("--cutoff-time", type=str, required=True,
                       help="Cutoff date (supports: YYYY-MM-DD, timestamp, or various date formats)")
    parser.add_argument("--horizon", type=int, default=24, help="Prediction horizon")
    parser.add_argument("--initial-balance", type=float, default=1000.0, help="Initial USD balance")
    parser.add_argument("--profit-threshold", type=float, default=0.015,
                       help="Minimum expected profit to take action")
    parser.add_argument("--min-confidence", type=float, default=0.01,
                       help="Minimum difference between best and second best action")
    parser.add_argument("--position-size", type=float, default=0.5,
                       help="Base position size as fraction of balance")
    
    args = parser.parse_args()
    
    # Parse cutoff time
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    
    compare_approaches(
        cutoff_time=cutoff_timestamp,
        horizon=args.horizon,
        initial_balance=args.initial_balance,
        profit_threshold=args.profit_threshold,
        min_confidence=args.min_confidence,
        position_size=args.position_size
    )
