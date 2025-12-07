"""Script for incremental training and trading evaluation."""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering import prepare_features, get_feature_columns
from app.models.xgboost_model import XGBoostProfitModel
from app.models.lstm_model import LSTMModel
from app.models.ensemble_model import EnsembleModel
from app.training.incremental_trainer import IncrementalTrainer
from app.trading.simulator import PaperTradingSimulator
from app.trading.strategy import TradingStrategy
from app.training.evaluator import evaluate_model_profit
from app.utils import parse_date_to_timestamp, format_timestamp


def run_incremental_trading(
    cutoff_time: int,
    model_type: str = "xgboost",
    initial_balance: float = 1000.0,
    horizon: int = 24,
    retrain_frequency: int = 1,
    full_retrain: bool = False
):
    """Run incremental training and trading simulation."""
    # Initialize database
    init_database()
    
    # Load all data
    print("Loading data...")
    df_full = get_data()
    df_full = df_full.sort_values("time").reset_index(drop=True)
    
    # Find cutoff index
    cutoff_idx = df_full[df_full["time"] <= cutoff_time].index[-1] if len(df_full[df_full["time"] <= cutoff_time]) > 0 else 0
    
    print(f"Cutoff time: {cutoff_time} ({format_timestamp(cutoff_time)})")
    print(f"Cutoff index: {cutoff_idx}")
    print(f"Total data points: {len(df_full)}")
    print(f"Training data: {cutoff_idx + 1}")
    print(f"Trading data: {len(df_full) - cutoff_idx - 1}")
    
    # Prepare features for all data
    print("Preparing features...")
    df_full = prepare_features(df_full, include_targets=False, horizon=horizon)
    
    # Get feature columns
    feature_cols = get_feature_columns(df_full)
    X_full = df_full[feature_cols]
    
    # Create model
    if model_type == "xgboost":
        model = XGBoostProfitModel(n_estimators=100, max_depth=6)
    elif model_type == "lstm":
        model = LSTMModel(sequence_length=24, epochs=20)
    elif model_type == "ensemble":
        model = EnsembleModel(
            models=[
                XGBoostProfitModel(n_estimators=100),
                LSTMModel(sequence_length=24, epochs=20)
            ],
            method="weighted"
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Create trainer
    trainer = IncrementalTrainer(model, horizon=horizon)
    
    # Initial training
    print("\n=== Initial Training ===")
    trainer.train_initial(X_full, df_full, cutoff_idx)
    
    # Initialize simulator and strategy
    simulator = PaperTradingSimulator(initial_usd=initial_balance)
    strategy = TradingStrategy(profit_threshold=0.001)
    
    # Run incremental trading
    print("\n=== Running Incremental Trading ===")
    
    trading_start_idx = cutoff_idx + 1
    retrain_count = 0
    trades_since_retrain = 0
    
    for idx in range(trading_start_idx, len(df_full)):
        current_price = df_full.iloc[idx]["close"]
        current_time = df_full.iloc[idx]["time"]
        
        # Get features for current point
        X_current = X_full.iloc[idx:idx+1]
        
        # Predict profit
        try:
            profit_pred = model.predict_profit(X_current)
        except Exception as e:
            print(f"Prediction error at index {idx}: {e}")
            continue
        
        # Decide action
        action = strategy.decide_action(
            profit_pred,
            current_price,
            simulator,
            current_time
        )
        
        # Get profit predictions for logging
        pred_buy = profit_pred.iloc[0]["profit_buy"]
        pred_sell = profit_pred.iloc[0]["profit_sell"]
        pred_hold = profit_pred.iloc[0]["profit_hold"]
        max_pred_profit = max(pred_buy, pred_sell, pred_hold)
        
        # Execute action
        balance_before = simulator.get_total_value(current_price)
        action_executed = strategy.execute_action(
            action,
            current_price,
            simulator,
            current_time
        )
        balance_after = simulator.get_total_value(current_price)
        
        # Record balance
        simulator.record_balance(current_price, current_time)
        
        # Log trade if executed
        if action_executed and action != "hold":
            trades_since_retrain += 1
            profit_change = balance_after - balance_before
            print(f"  [{format_timestamp(current_time)}] {action.upper()}: Price=${current_price:.2f}, "
                  f"Profit predictions: buy={pred_buy:.4f}, sell={pred_sell:.4f}, hold={pred_hold:.4f}, "
                  f"Balance: ${balance_before:.2f} -> ${balance_after:.2f} (${profit_change:+.2f})")
        
        # Retrain periodically
        if (idx - trading_start_idx) % retrain_frequency == 0:
            retrain_count += 1
            print(f"\n=== Retraining {retrain_count} at index {idx} ===")
            print(f"Time: {format_timestamp(current_time)}")
            print(f"Current price: ${current_price:.2f}")
            print(f"Current balance: ${simulator.get_total_value(current_price):.2f}")
            print(f"Trades since last retrain: {trades_since_retrain}")
            print(f"Total trades: {len(simulator.trades)}")
            
            trainer.retrain(
                X_full,
                df_full,
                idx,
                full_retrain=full_retrain
            )
            
            trades_since_retrain = 0
            print(f"Retraining completed. Next prediction: buy={pred_buy:.4f}, sell={pred_sell:.4f}, hold={pred_hold:.4f}, "
                  f"best_action={action}, expected_profit={max_pred_profit:.4f}")
    
    # Calculate final metrics
    final_price = df_full.iloc[-1]["close"]
    metrics = simulator.get_metrics(final_price)
    
    print("\n=== Trading Results ===")
    print(f"Initial Value: ${metrics['initial_value']:.2f}")
    print(f"Final Value: ${metrics['final_value']:.2f}")
    print(f"Total Profit: ${metrics['total_profit']:.2f}")
    print(f"ROI: {metrics['roi']:.2f}%")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.4f}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
    print(f"Total Trades: {metrics['total_trades']}")
    print(f"Win Rate: {metrics['win_rate']:.2f}%")
    print(f"\nBuy & Hold Profit: ${metrics['buy_hold_profit']:.2f}")
    print(f"Buy & Hold ROI: {metrics['buy_hold_roi']:.2f}%")
    print(f"vs Buy & Hold: ${metrics['vs_buy_hold']:.2f}")
    
    return {
        "model": model,
        "simulator": simulator,
        "strategy": strategy,
        "metrics": metrics,
        "trades_df": simulator.get_trades_df(),
        "balance_df": simulator.get_balance_df()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run incremental trading evaluation")
    parser.add_argument("--cutoff-time", type=str, required=True, 
                       help="Cutoff date (supports: YYYY-MM-DD, timestamp, or various date formats)")
    parser.add_argument("--model-type", type=str, default="xgboost", choices=["xgboost", "lstm", "ensemble"])
    parser.add_argument("--initial-balance", type=float, default=1000.0, help="Initial USD balance")
    parser.add_argument("--horizon", type=int, default=24, help="Prediction horizon")
    parser.add_argument("--retrain-frequency", type=int, default=1, help="Retrain every N periods")
    parser.add_argument("--full-retrain", action="store_true", help="Use full retrain instead of incremental")
    
    args = parser.parse_args()
    
    # Parse cutoff time
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    
    run_incremental_trading(
        cutoff_time=cutoff_timestamp,
        model_type=args.model_type,
        initial_balance=args.initial_balance,
        horizon=args.horizon,
        retrain_frequency=args.retrain_frequency,
        full_retrain=args.full_retrain
    )
