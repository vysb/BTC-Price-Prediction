"""Script for incremental training and trading evaluation."""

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

# LSTM import is optional (requires TensorFlow)
LSTM_AVAILABLE = False
LSTMModel = None
try:
    from app.models.lstm_model import LSTMModel, TENSORFLOW_AVAILABLE
    # Check if TensorFlow is actually available
    LSTM_AVAILABLE = TENSORFLOW_AVAILABLE
except (ImportError, AttributeError):
    LSTM_AVAILABLE = False
    LSTMModel = None
from app.training.incremental_trainer import IncrementalTrainer
from app.trading.simulator import PaperTradingSimulator
from app.trading.strategy import TradingStrategy
from app.trading.smart_strategy import SmartTradingStrategy
from app.training.evaluator import evaluate_model_profit
from app.trading.signals import get_all_signals, print_signals_summary, export_signals_csv, export_signals_json
from app.utils import parse_date_to_timestamp, format_timestamp


def run_incremental_trading(
    cutoff_time: int,
    model_type: str = "xgboost",
    target_type: str = "profit",
    initial_balance: float = 1000.0,
    horizon: int = 24,
    retrain_frequency: int = 1,
    full_retrain: bool = False,
    profit_threshold: float = 0.003,
    min_confidence: float = 0.001,
    use_smart_strategy: bool = False,
    position_size: float = 0.5,
    min_trade_interval: int = 0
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
    
    # Prepare features for all data (use improved features)
    print("Preparing features...")
    df_full = prepare_features_v2(
        df_full, 
        include_targets=False, 
        target_type=target_type,
        horizon=horizon
    )
    
    # Get feature columns
    feature_cols = get_feature_columns(df_full)
    X_full = df_full[feature_cols]
    
    print(f"Target type: {target_type}")
    
    # Create model based on type and target
    if target_type == "direction":
        if model_type == "xgboost":
            model = DirectionModel(n_estimators=100, max_depth=6)
        else:
            raise ValueError(f"Direction target only supports xgboost model type, got {model_type}")
    elif model_type == "xgboost":
        model = XGBoostProfitModel(n_estimators=100, max_depth=6)
    elif model_type == "lightgbm":
        model = LightGBMProfitModel(n_estimators=100, max_depth=6)
    elif model_type == "catboost":
        model = CatBoostProfitModel(n_estimators=100, max_depth=6)
    elif model_type == "random_forest":
        model = RandomForestProfitModel(n_estimators=100, max_depth=10)
    elif model_type == "lstm":
        if not LSTM_AVAILABLE:
            raise ValueError("LSTM model requires TensorFlow. Install with: pip install tensorflow")
        model = LSTMModel(sequence_length=24, epochs=20)
    elif model_type == "ensemble":
        # Create diverse ensemble
        models_list = [
            XGBoostProfitModel(n_estimators=100, max_depth=6),
            LightGBMProfitModel(n_estimators=100, max_depth=6),
            CatBoostProfitModel(n_estimators=100, max_depth=6),
            RandomForestProfitModel(n_estimators=100, max_depth=10)
        ]
        
        # Add LSTM if available
        if LSTM_AVAILABLE:
            models_list.append(LSTMModel(sequence_length=24, epochs=20))
        
        model = EnsembleModel(
            models=models_list,
            method="weighted",
            use_diversity_selection=True
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Create trainer
    trainer = IncrementalTrainer(model, horizon=horizon)
    
    # Initial training
    print("\n=== Initial Training ===")
    trainer.train_initial(X_full, df_full, cutoff_idx)
    
    # Initialize simulator and strategy
    # Use higher threshold to account for fees and reduce false signals
    simulator = PaperTradingSimulator(initial_usd=initial_balance, fee_rate=0.001)
    
    # Use smart strategy by default (better results)
    if use_smart_strategy:
        strategy = SmartTradingStrategy(
            profit_threshold=profit_threshold,
            min_confidence=min_confidence,
            fees=0.001,
            position_size=position_size
        )
    else:
        strategy = TradingStrategy(
            profit_threshold=profit_threshold,
            min_confidence_diff=min_confidence,
            fees=0.001,
            position_size=position_size
        )
    
    # Run incremental trading
    print("\n=== Running Incremental Trading ===")
    
    trading_start_idx = cutoff_idx + 1
    retrain_count = 0
    trades_since_retrain = 0
    last_trade_time = None  # Track time of last trade for interval limiting
    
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
        
        # Enforce minimum trade interval
        if min_trade_interval > 0 and action != "hold" and last_trade_time is not None:
            time_since_last_trade = current_time - last_trade_time
            hours_since_last_trade = time_since_last_trade / 3600  # Convert seconds to hours
            if hours_since_last_trade < min_trade_interval:
                action = "hold"  # Force hold if interval not met
                if idx % 100 == 0:  # Log occasionally to avoid spam
                    print(f"  [DEBUG] Trade blocked by interval: {hours_since_last_trade:.2f}h < {min_trade_interval}h")
        
        # Get profit predictions for logging
        pred_buy = profit_pred.iloc[0]["profit_buy"]
        pred_sell = profit_pred.iloc[0]["profit_sell"]
        pred_hold = profit_pred.iloc[0]["profit_hold"]
        # Handle NaN values in max calculation
        profits_list = [p for p in [pred_buy, pred_sell, pred_hold] if not pd.isna(p)]
        max_pred_profit = max(profits_list) if profits_list else 0.0
        
        # Execute action
        balance_before = simulator.get_total_value(current_price)
        
        # Pass profit predictions for dynamic position sizing (if strategy supports it)
        if hasattr(strategy, '_calculate_position_size'):
            action_executed = strategy.execute_action(
                action,
                current_price,
                simulator,
                current_time,
                profit_predictions=profit_pred
            )
        else:
            action_executed = strategy.execute_action(
                action,
                current_price,
                simulator,
                current_time
            )
        
        balance_after = simulator.get_total_value(current_price)
        profit_change = balance_after - balance_before
        
        # Record balance
        simulator.record_balance(current_price, current_time)
        
        # Log trade if executed
        if action_executed and action != "hold":
            trades_since_retrain += 1
            last_trade_time = current_time  # Update last trade time
            # Log executed trade with quantities
            last_trade = simulator.trades[-1] if simulator.trades else None
            if last_trade:
                action_label = "BUY" if action == "buy" else "SELL"
                amount_usd = last_trade.quantity * last_trade.price
                # Enhanced trade logging - all signals visible
                print(f"\n{'='*70}")
                print(f"📊 TRADE SIGNAL #{len(simulator.trades)}: {action_label}")
                print(f"{'='*70}")
                print(f"  Time: {format_timestamp(current_time)}")
                print(f"  Action: {action_label}")
                print(f"  Price: ${current_price:.2f} (execution: ${last_trade.price:.2f})")
                print(f"  Quantity: {last_trade.quantity:.8f} BTC")
                print(f"  Amount: ${amount_usd:.2f} USD")
                print(f"  Fee: ${last_trade.fee:.2f}")
                print(f"  Balance before: ${balance_before:.2f}")
                print(f"  Balance after: ${balance_after:.2f}")
                print(f"  Profit change: ${profit_change:+.2f}")
                print(f"  USD balance: ${simulator.position.usd_amount:.2f}")
                print(f"  BTC balance: {simulator.position.btc_amount:.8f} BTC (${simulator.position.btc_amount * current_price:.2f})")
                print(f"  Predictions: buy={pred_buy:.4f}, sell={pred_sell:.4f}, hold={pred_hold:.4f}")
                print(f"{'='*70}\n")
        elif action != "hold" and not action_executed:
            # Log when action was decided but not executed (for debugging)
            if idx % 100 == 0:  # Log occasionally to avoid spam
                print(f"  [DEBUG] Action '{action}' decided but not executed at {format_timestamp(current_time)}")
            # Get position size info from last trade
            if simulator.trades:
                last_trade = simulator.trades[-1]
                if action == "buy":
                    position_info = f"Bought: {last_trade.quantity:.8f} BTC for ${last_trade.quantity * last_trade.price:.2f}"
                elif action == "sell":
                    position_info = f"Sold: {last_trade.quantity:.8f} BTC for ${last_trade.quantity * last_trade.price:.2f}"
                else:
                    position_info = ""
            else:
                position_info = ""
            
            print(f"  [{format_timestamp(current_time)}] {action.upper()}: Price=${current_price:.2f}, "
                  f"Profit predictions: buy={pred_buy:.4f}, sell={pred_sell:.4f}, hold={pred_hold:.4f}, "
                  f"Balance: ${balance_before:.2f} -> ${balance_after:.2f} (${profit_change:+.2f})")
            if position_info:
                print(f"    {position_info}")
            print(f"    USD balance: ${simulator.position.usd_amount:.2f}, "
                  f"BTC balance: {simulator.position.btc_amount:.8f} BTC (${simulator.position.btc_amount * current_price:.2f})")
        
        # Retrain periodically
        if (idx - trading_start_idx) % retrain_frequency == 0:
            retrain_count += 1
            total_value = simulator.get_total_value(current_price)
            print(f"\n=== Retraining {retrain_count} at index {idx} ===")
            print(f"Time: {format_timestamp(current_time)}")
            print(f"Current price: ${current_price:.2f}")
            print(f"Current balance: ${total_value:.2f}")
            print(f"USD balance: ${simulator.position.usd_amount:.2f}")
            print(f"BTC balance: {simulator.position.btc_amount:.8f} BTC (${simulator.position.btc_amount * current_price:.2f})")
            print(f"Trades since last retrain: {trades_since_retrain}")
            print(f"Total trades: {len(simulator.trades)}")
            print(f"Last trade time: {format_timestamp(last_trade_time) if last_trade_time else 'None'}")
            print(f"Min trade interval: {min_trade_interval}h")
            # Quick summary of the most recent trade (if any)
            if simulator.trades:
                lt = simulator.trades[-1]
                trade_label = "BUY" if lt.action == "buy" else "SELL"
                amount_usd = lt.quantity * lt.price
                print(f"Last trade: [{format_timestamp(lt.timestamp)}] {trade_label} "
                      f"Qty={lt.quantity:.8f} BTC at ${lt.price:.2f} (Amount=${amount_usd:.2f}, Fee=${lt.fee:.2f})")
            # Show recent predictions for debugging
            if not pd.isna(pred_buy) and not pd.isna(pred_sell) and not pd.isna(pred_hold):
                print(f"Recent predictions: buy={pred_buy:.4f}, sell={pred_sell:.4f}, hold={pred_hold:.4f}")
                print(f"Thresholds: profit_threshold={profit_threshold:.4f}, min_confidence={min_confidence:.4f}")
            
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
    
    # Get final balances
    final_price = df_full.iloc[-1]["close"]
    final_usd = simulator.position.usd_amount
    final_btc = simulator.position.btc_amount
    
    print("\n=== Trading Results ===")
    print(f"Initial Value: ${metrics['initial_value']:.2f}")
    print(f"Final Value: ${metrics['final_value']:.2f}")
    print(f"Final USD balance: ${final_usd:.2f}")
    print(f"Final BTC balance: {final_btc:.8f} BTC (${final_btc * final_price:.2f})")
    print(f"Total Profit: ${metrics['total_profit']:.2f}")
    print(f"ROI: {metrics['roi']:.2f}%")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.4f}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
    print(f"Total Trades: {metrics['total_trades']}")
    print(f"Win Rate: {metrics['win_rate']:.2f}%")
    print(f"\nBuy & Hold Profit: ${metrics['buy_hold_profit']:.2f}")
    print(f"Buy & Hold ROI: {metrics['buy_hold_roi']:.2f}%")
    print(f"vs Buy & Hold: ${metrics['vs_buy_hold']:.2f}")
    
    # Print all trading signals summary
    print_signals_summary(simulator)
    
    return {
        "model": model,
        "simulator": simulator,
        "strategy": strategy,
        "metrics": metrics,
        "trades_df": simulator.get_trades_df(),
        "balance_df": simulator.get_balance_df(),
        "signals": get_all_signals(simulator)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run incremental trading evaluation")
    parser.add_argument("--cutoff-time", type=str, required=True, 
                       help="Cutoff date (supports: YYYY-MM-DD, timestamp, or various date formats)")
    parser.add_argument("--model-type", type=str, default="xgboost", 
                       choices=["xgboost", "lightgbm", "catboost", "random_forest", "lstm", "ensemble", "direction"])
    parser.add_argument("--target-type", type=str, default="profit", choices=["profit", "direction"],
                       help="Target type: profit (regression) or direction (classification)")
    parser.add_argument("--initial-balance", type=float, default=1000.0, help="Initial USD balance")
    parser.add_argument("--horizon", type=int, default=24, help="Prediction horizon")
    parser.add_argument("--retrain-frequency", type=int, default=1, help="Retrain every N periods")
    parser.add_argument("--full-retrain", action="store_true", help="Use full retrain instead of incremental")
    parser.add_argument("--profit-threshold", type=float, default=0.015, 
                       help="Minimum expected profit to take action (default: 0.015 = 1.5%%, tested optimal: 0.015)")
    parser.add_argument("--min-confidence", type=float, default=0.01,
                       help="Minimum difference between best and second best action (default: 0.01 = 1%%, tested optimal: 0.01)")
    parser.add_argument("--use-smart-strategy", action="store_true", default=True,
                       help="Use smart strategy with trend following and risk management (default: True)")
    parser.add_argument("--position-size", type=float, default=0.5,
                       help="Base position size as fraction of balance (default: 0.5 = 50%%)")
    parser.add_argument("--min-trade-interval", type=int, default=0,
                       help="Minimum hours between trades (0 = no limit, default: 0)")
    parser.add_argument("--export-signals", type=str, choices=["json", "csv", "both"], default=None,
                       help="Export trading signals to file (json, csv, or both)")
    parser.add_argument("--signals-file", type=str, default="data/trading_signals",
                       help="Base filename for exported signals (default: data/trading_signals)")
    
    args = parser.parse_args()
    
    # Parse cutoff time
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    
    result = run_incremental_trading(
        cutoff_time=cutoff_timestamp,
        model_type=args.model_type,
        target_type=args.target_type,
        initial_balance=args.initial_balance,
        horizon=args.horizon,
        retrain_frequency=args.retrain_frequency,
        full_retrain=args.full_retrain,
        profit_threshold=args.profit_threshold,
        min_confidence=args.min_confidence,
        use_smart_strategy=args.use_smart_strategy,
        position_size=args.position_size,
        min_trade_interval=args.min_trade_interval
    )
    
    # Export signals if requested
    if args.export_signals:
        simulator = result["simulator"]
        base_path = args.signals_file
        
        if args.export_signals in ["json", "both"]:
            export_signals_json(simulator, f"{base_path}.json")
        
        if args.export_signals in ["csv", "both"]:
            export_signals_csv(simulator, f"{base_path}.csv")
