"""Script to evaluate neural network model with comprehensive metrics."""

import sys
import argparse
from pathlib import Path
from typing import Dict, Optional
import pandas as pd
import numpy as np
import json
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

from app.database import get_data, init_database
from app.feature_engineering import get_feature_columns
from app.feature_engineering_v2 import prepare_features_v2
from app.models.neural_direction_model import NeuralDirectionModel
from app.training.metrics import (
    calculate_direction_accuracy,
    calculate_trend_hit_rate,
    calculate_profitable_trade_ratio,
    calculate_expected_return_per_trade,
    calculate_sharpe_ratio,
    calculate_position_timing_quality,
    calculate_baseline_metrics,
    compare_with_baseline,
    calculate_additional_metrics,
    calculate_composite_metric
)
from app.trading.simulator import PaperTradingSimulator
from app.utils import parse_date_to_timestamp, format_timestamp
from tqdm import tqdm


def simulate_trading(
    model: NeuralDirectionModel,
    X: pd.DataFrame,
    df: pd.DataFrame,
    initial_balance: float = 1000.0,
    fees: float = 0.001,
    min_confidence: float = 0.5,
    horizon: int = 24,
    price_col: str = "close",
    time_col: str = "time"
) -> Dict:
    """Simulate trading with the model and collect trade information.
    
    Optimized version with batch predictions.
    
    Args:
        model: Trained neural model
        X: Feature matrix
        df: DataFrame with price data
        initial_balance: Initial balance in USD
        fees: Trading fee rate
        min_confidence: Minimum confidence threshold for taking action
        price_col: Column name for price
        time_col: Column name for time
        
    Returns:
        Dictionary with simulation results including trades
    """
    simulator = PaperTradingSimulator(initial_usd=initial_balance, fee_rate=fees)
    
    trades = []
    predictions = []
    confidences = []
    actions_taken = []
    
    # Track buy prices for profit calculation
    current_buy_price = None
    current_buy_quantity = None
    current_usd_spent = None
    current_buy_time = None  # Track when we bought to enforce minimum holding period
    
    # Get valid indices
    valid_indices = [i for i in range(len(df)) if i >= model.sequence_length]
    n_valid = len(valid_indices)
    
    print(f"\nMaking predictions for {len(df)} data points...", flush=True)
    print(f"Will process {n_valid} valid indices (skipping first {model.sequence_length})", flush=True)
    
    # OPTIMIZATION: Make all predictions at once using batch processing
    print(f"Step 1/2: Preparing sequences for batch prediction...", flush=True)
    start_time = time.time()
    
    # Scale all features once
    if not hasattr(model, 'feature_columns') or model.feature_columns is None:
        raise ValueError("Model must have feature_columns set. Make sure model is properly loaded.")
    
    # Ensure we have the right columns
    missing_cols = [col for col in model.feature_columns if col not in X.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns: {missing_cols[:10]}...")
    
    X_array = X[model.feature_columns].values
    X_scaled = model.scaler.transform(X_array)
    
    # Create all sequences
    X_seq_list = []
    seq_to_idx_map = []  # Map sequence index to original data index
    
    for idx in tqdm(valid_indices, desc="Creating sequences"):
        # Get sequence ending at idx
        seq_start = max(0, idx - model.sequence_length + 1)
        seq = X_scaled[seq_start:idx+1]
        
        # Pad if necessary
        if len(seq) < model.sequence_length:
            padding = np.tile(seq[0:1], (model.sequence_length - len(seq), 1))
            seq = np.vstack([padding, seq])
        
        X_seq_list.append(seq)
        seq_to_idx_map.append(idx)
    
    # Convert to numpy array
    X_seq_array = np.array(X_seq_list)
    print(f"✓ Created {len(X_seq_list)} sequences in {time.time() - start_time:.2f}s", flush=True)
    
    # Batch predict
    print(f"Step 2/2: Running batch predictions...", flush=True)
    start_time = time.time()
    
    model.model.eval()
    import torch
    
    # Process in batches to avoid memory issues
    batch_size = 128
    all_directions = []
    all_confidences = []
    
    for batch_start in tqdm(range(0, len(X_seq_array), batch_size), desc="Batch predictions"):
        batch_end = min(batch_start + batch_size, len(X_seq_array))
        batch_X = X_seq_array[batch_start:batch_end]
        
        X_tensor = torch.FloatTensor(batch_X).to(model.device)
        
        with torch.no_grad():
            logits, confidence = model.model(X_tensor)
            _, predicted = torch.max(logits, 1)
            predicted = predicted.cpu().numpy()
            confidence = confidence.cpu().numpy().flatten()
        
        # Map indices to labels
        direction_map = {0: "buy", 1: "sell", 2: "hold"}
        directions = np.array([direction_map[idx] for idx in predicted])
        
        all_directions.extend(directions)
        all_confidences.extend(confidence.tolist())
    
    print(f"✓ Completed {len(all_directions)} predictions in {time.time() - start_time:.2f}s", flush=True)
    
    # Now simulate trading with predictions
    print(f"Simulating trades...", flush=True)
    for i, idx in enumerate(tqdm(valid_indices, desc="Trading simulation")):
        direction = all_directions[i]
        conf = all_confidences[i]
        
        current_price = df.iloc[idx][price_col]
        current_time = df.iloc[idx][time_col]
        
        predictions.append(direction)
        confidences.append(conf)
        
        # Decide action based on confidence threshold
        action = "hold"
        if conf >= min_confidence:
            action = direction
        
        actions_taken.append(action)
        
        # Execute trade if action is buy or sell
        if action == "buy" and simulator.position.usd_amount > 0:
            # Only buy if we don't already have a position
            if simulator.position.btc_amount == 0:
                # Get balance before to calculate how much we spent
                balance_before_buy = simulator.position.usd_amount
                success = simulator.execute_buy(current_price, current_time)
                if success:
                    # Calculate what we actually paid (USD spent)
                    usd_spent = balance_before_buy - simulator.position.usd_amount
                    # Store buy price and quantity for profit calculation
                    current_buy_price = current_price
                    current_buy_quantity = simulator.position.btc_amount
                    current_usd_spent = usd_spent
                    current_buy_time = current_time
                    trades.append({
                        "type": "buy",
                        "price": current_price,
                        "quantity": current_buy_quantity,
                        "time": current_time,
                        "confidence": conf,
                        "usd_spent": usd_spent
                    })
        
        # Check if we should sell (exit position)
        # This applies regardless of model prediction - check take profit and stop loss
        if simulator.position.btc_amount > 0:
            quantity = simulator.position.btc_amount
            should_sell = False
            sell_reason = None
            
            if current_buy_time is not None and current_buy_price is not None:
                time_held = current_time - current_buy_time
                # Minimum holding period: at least horizon hours (in seconds: horizon * 3600)
                min_hold_time = horizon * 3600
                
                # Calculate profit percentage so far
                price_change_pct = (current_price - current_buy_price) / current_buy_price
                # Target: at least min_profit_threshold + fees
                target_profit = 0.015 + 2 * fees  # Same as in labeling
                stop_loss_threshold = -(target_profit * 0.5)  # Stop loss at 50% of target
                
                # Sell conditions (in priority order):
                # 1. Stop loss - price dropped significantly (protect against buying at peaks)
                if price_change_pct <= stop_loss_threshold:
                    should_sell = True
                    sell_reason = "stop_loss"
                # 2. Take profit - price has risen enough (capture profits early)
                elif price_change_pct >= target_profit:
                    should_sell = True
                    sell_reason = "take_profit"
                # 3. Model predicts sell AND we've held for minimum time
                elif action == "sell" and time_held >= min_hold_time:
                    should_sell = True
                    sell_reason = "model_signal_after_hold_period"
            elif action == "sell":
                # Fallback: if we can't track time, sell on model signal
                should_sell = True
                sell_reason = "model_signal_fallback"
            
            if should_sell:
                # Get balance before to calculate revenue
                balance_before_sell = simulator.position.usd_amount
                success = simulator.execute_sell(current_price, current_time)
                if success:
                    # Calculate revenue from sell (USD received)
                    usd_received = simulator.position.usd_amount - balance_before_sell
                
                # Calculate profit correctly: revenue - cost
                if current_usd_spent is not None and current_usd_spent > 0:
                    profit_usd = usd_received - current_usd_spent
                    profit_pct = profit_usd / current_usd_spent if current_usd_spent > 0 else 0.0
                elif current_buy_price is not None and current_buy_price > 0 and quantity > 0:
                    # Fallback: estimate from prices
                    buy_cost = current_buy_price * quantity / (1 - fees)
                    sell_revenue = current_price * quantity * (1 - fees)
                    profit_usd = sell_revenue - buy_cost
                    profit_pct = profit_usd / buy_cost if buy_cost > 0 else 0.0
                else:
                    profit_usd = 0.0
                    profit_pct = 0.0
                
                trades.append({
                    "type": "sell",
                    "price": current_price,
                    "quantity": quantity,
                    "time": current_time,
                    "confidence": conf,
                    "profit": profit_usd,
                    "profit_pct": profit_pct,
                    "buy_price": current_buy_price,
                    "usd_received": usd_received,
                    "usd_spent": current_usd_spent,
                    "sell_reason": sell_reason
                })
                # Reset buy tracking
                current_buy_price = None
                current_buy_quantity = None
                current_usd_spent = None
                current_buy_time = None
        
        # Record balance
        simulator.record_balance(current_price, current_time)
    
    print(f"✓ Trading simulation completed. Total trades: {len(trades)}", flush=True)
    
    # Log all trades
    print(f"\n" + "="*60, flush=True)
    print(f"TRADE LOG (All Buy/Sell Signals)", flush=True)
    print("="*60, flush=True)
    for i, trade in enumerate(trades, 1):
        trade_type = trade.get("type", "unknown").upper()
        price = trade.get("price", 0)
        time_val = trade.get("time", 0)
        conf = trade.get("confidence", 0.0)
        quantity = trade.get("quantity", 0)
        profit = trade.get("profit", None)
        
        time_str = format_timestamp(time_val) if time_val > 0 else "N/A"
        
        if profit is not None:
            print(f"  {i}. {trade_type:4s} | Price: ${price:10.2f} | Time: {time_str} | "
                  f"Confidence: {conf:.3f} | Quantity: {quantity:.6f} | Profit: ${profit:.2f}", flush=True)
        else:
            print(f"  {i}. {trade_type:4s} | Price: ${price:10.2f} | Time: {time_str} | "
                  f"Confidence: {conf:.3f} | Quantity: {quantity:.6f}", flush=True)
    print("="*60, flush=True)
    
    # Calculate final metrics
    final_price = df.iloc[-1][price_col]
    metrics = simulator.get_metrics(final_price)
    
    # Add trade information with full details
    metrics["trades"] = trades
    metrics["predictions"] = predictions
    metrics["confidences"] = confidences
    metrics["actions_taken"] = actions_taken
    
    return metrics


def evaluate_neural_model(
    model_path: str,
    cutoff_time: int,
    horizon: int = 24,
    initial_balance: float = 1000.0,
    fees: float = 0.001,
    min_confidence: float = 0.5,
    output_dir: Optional[str] = None
) -> Dict:
    """Evaluate neural network model on test data.
    
    Args:
        model_path: Path to saved model
        cutoff_time: Cutoff timestamp (test data will be after this)
        horizon: Prediction horizon
        initial_balance: Initial balance for simulation
        fees: Trading fee rate
        min_confidence: Minimum confidence threshold
        output_dir: Directory to save results
        
    Returns:
        Dictionary with evaluation results
    """
    # Initialize database
    init_database()
    
    # Load model
    print(f"[1/5] Loading model from {model_path}", flush=True)
    start_time = time.time()
    model = NeuralDirectionModel()
    model.load(model_path)
    print(f"✓ Model loaded in {time.time() - start_time:.2f}s", flush=True)
    
    # Load test data (after cutoff)
    print(f"\n[2/5] Loading test data after cutoff time: {format_timestamp(cutoff_time)}", flush=True)
    start_time = time.time()
    df_test = get_data(start_time=cutoff_time)
    
    if len(df_test) == 0:
        raise ValueError("No test data found after cutoff time")
    
    print(f"✓ Loaded {len(df_test)} test records in {time.time() - start_time:.2f}s", flush=True)
    print(f"  Time range: {format_timestamp(df_test['time'].min())} to {format_timestamp(df_test['time'].max())}", flush=True)
    
    # Sort by time
    df_test = df_test.sort_values("time").reset_index(drop=True)
    
    # Prepare features
    print(f"\n[3/5] Preparing features (this may take a while)...", flush=True)
    print(f"  Estimated time: ~{len(df_test) * 0.001:.1f} seconds for {len(df_test)} records", flush=True)
    start_time = time.time()
    df_test = prepare_features_v2(
        df_test,
        include_targets=False,
        target_type="direction",
        horizon=horizon
    )
    
    # Get feature columns
    feature_cols = get_feature_columns(df_test)
    X_test = df_test[feature_cols].copy()
    
    print(f"✓ Features prepared in {time.time() - start_time:.2f}s", flush=True)
    print(f"  Features: {len(feature_cols)}, Shape: {X_test.shape}", flush=True)
    
    # Run simulation
    print(f"\n[4/5] Running trading simulation...", flush=True)
    print("="*60, flush=True)
    start_time = time.time()
    simulation_results = simulate_trading(
        model,
        X_test,
        df_test,
        initial_balance=initial_balance,
        fees=fees,
        min_confidence=min_confidence
    )
    
    print(f"✓ Simulation completed in {time.time() - start_time:.2f}s", flush=True)
    
    # Calculate actual directions from future prices
    print(f"\n[5/5] Calculating metrics...", flush=True)
    print("  Calculating actual directions from future prices...", flush=True)
    df_test_sorted = df_test.sort_values("time").reset_index(drop=True)
    future_prices = df_test_sorted["close"].shift(-horizon)
    returns = (future_prices - df_test_sorted["close"]) / df_test_sorted["close"]
    
    # Create actual direction labels
    actual_directions = []
    for ret in returns:
        if pd.isna(ret):
            actual_directions.append("hold")
        elif ret >= 0.015 + 2 * fees:  # Profitable buy threshold
            actual_directions.append("buy")
        elif ret <= -(0.015 + 2 * fees):  # Profitable sell threshold
            actual_directions.append("sell")
        else:
            actual_directions.append("hold")
    
    actual_directions = np.array(actual_directions)
    
    # Get predictions (align with actual directions)
    print(f"  Aligning predictions with actual directions...", flush=True)
    predictions = np.array(simulation_results["predictions"])
    if len(predictions) < len(actual_directions):
        # Pad predictions
        predictions = np.concatenate([np.array(["hold"] * (len(actual_directions) - len(predictions))), predictions])
    elif len(predictions) > len(actual_directions):
        predictions = predictions[-len(actual_directions):]
    
    # Calculate metrics
    print("  Calculating direction accuracy...", flush=True)
    direction_acc = calculate_direction_accuracy(predictions, actual_directions)
    print(f"    ✓ Direction accuracy: {direction_acc:.4f} ({direction_acc*100:.2f}%)", flush=True)
    
    print("  Calculating trend hit rate...", flush=True)
    trend_hit_rate = calculate_trend_hit_rate(
        predictions,
        actual_directions,
        returns.fillna(0).values,
        threshold=0.015
    )
    print(f"    ✓ Trend hit rate: {trend_hit_rate:.4f} ({trend_hit_rate*100:.2f}%)", flush=True)
    
    # Extract buy/sell pairs from trades
    print("  Extracting buy-sell pairs from trades...", flush=True)
    trades = simulation_results.get("trades", [])
    buy_prices = []
    sell_prices = []
    
    i = 0
    while i < len(trades):
        trade = trades[i]
        if isinstance(trade, dict) and trade.get("type") == "buy":
            # Find corresponding sell
            j = i + 1
            while j < len(trades):
                next_trade = trades[j]
                if isinstance(next_trade, dict) and next_trade.get("type") == "sell":
                    buy_prices.append(trade.get("price", 0))
                    sell_prices.append(next_trade.get("price", 0))
                    break
                j += 1
            i = j + 1 if j < len(trades) else len(trades)
        else:
            i += 1
    
    profitable_ratio = 0.0
    expected_return = 0.0
    
    if len(buy_prices) > 0:
        buy_prices = np.array(buy_prices)
        sell_prices = np.array(sell_prices)
        
        # Check all trades are profitable (buy_price < sell_price)
        all_profitable = np.all(buy_prices < sell_prices)
        print(f"    ✓ Found {len(buy_prices)} buy-sell pairs", flush=True)
        print(f"    Checking profitability: {'✓ ALL TRADES PROFITABLE' if all_profitable else '✗ SOME TRADES NOT PROFITABLE'}", flush=True)
        
        if not all_profitable:
            invalid_pairs = np.where(buy_prices >= sell_prices)[0]
            print(f"    ⚠️  WARNING: {len(invalid_pairs)} pairs with buy_price >= sell_price", flush=True)
            for idx in invalid_pairs[:5]:  # Show first 5
                print(f"      Pair {idx}: buy=${buy_prices[idx]:.2f}, sell=${sell_prices[idx]:.2f}", flush=True)
        else:
            print(f"    ✓ SUCCESS: All {len(buy_prices)} trades are profitable (buy_price < sell_price)", flush=True)
        
        profitable_ratio, profitable_count, total_count = calculate_profitable_trade_ratio(buy_prices, sell_prices, fees=fees)
        print(f"    Profitable pairs: {profitable_count}/{total_count} ({profitable_ratio*100:.2f}%)", flush=True)
        expected_return = calculate_expected_return_per_trade(buy_prices, sell_prices, fees=fees)
        print(f"    Expected return per trade: {expected_return:.4f} ({expected_return*100:.2f}%)", flush=True)
    else:
        print("    ⚠️  No buy-sell pairs found", flush=True)
    
    # Additional metrics from trades
    # Convert trades to list of dicts for calculate_additional_metrics
    trade_dicts = []
    for trade in trades:
        if isinstance(trade, dict):
            trade_dicts.append(trade)
        else:
            # If it's a Trade object, convert to dict
            trade_dicts.append({
                "profit": getattr(trade, "profit", 0.0),
                "type": getattr(trade, "action", "unknown")
            })
    
    trade_profits = [t.get("profit", 0.0) for t in trade_dicts]
    if trade_profits:
        returns_array = np.array(trade_profits) / initial_balance
        sharpe = calculate_sharpe_ratio(returns_array)
    else:
        sharpe = 0.0
    
    additional_metrics = calculate_additional_metrics(trade_dicts, initial_balance=initial_balance)
    
    # Baseline metrics
    baseline_metrics = calculate_baseline_metrics(
        df_test_sorted["close"],
        returns.fillna(0),
        fees=fees,
        horizon=horizon
    )
    
    # Model metrics dictionary
    model_metrics = {
        "direction_accuracy": direction_acc,
        "trend_hit_rate": trend_hit_rate,
        "profitable_trade_ratio": profitable_ratio,
        "expected_return_per_trade": expected_return,
        "sharpe_ratio": sharpe
    }
    model_metrics.update(additional_metrics)
    
    # Compare with baseline
    comparison = compare_with_baseline(model_metrics, baseline_metrics)
    
    # Composite metric
    composite = calculate_composite_metric(
        direction_accuracy=direction_acc,
        trend_hit_rate=trend_hit_rate,
        profitable_trade_ratio=profitable_ratio,
        expected_return_per_trade=expected_return
    )
    
    # Compile results
    results = {
        "model_metrics": model_metrics,
        "baseline_metrics": baseline_metrics,
        "comparison": comparison,
        "composite_metric": composite,
        "simulation_results": {
            "final_balance": simulation_results.get("final_balance", initial_balance),
            "total_profit": simulation_results.get("total_profit", 0.0),
            "roi": simulation_results.get("roi", 0.0),
            "n_trades": len(simulation_results.get("trades", [])),
            "trades": simulation_results.get("trades", [])
        },
        "configuration": {
            "cutoff_time": cutoff_time,
            "cutoff_time_formatted": format_timestamp(cutoff_time),
            "horizon": horizon,
            "initial_balance": initial_balance,
            "fees": fees,
            "min_confidence": min_confidence,
            "n_test_samples": len(df_test)
        }
    }
    
    # Print results
    print("\n" + "="*60, flush=True)
    print("EVALUATION RESULTS", flush=True)
    print("="*60, flush=True)
    print("\nModel Metrics:")
    print(f"  Direction Accuracy: {direction_acc:.4f} ({direction_acc*100:.2f}%)")
    print(f"  Trend Hit Rate: {trend_hit_rate:.4f} ({trend_hit_rate*100:.2f}%)")
    print(f"  Profitable Trade Ratio: {profitable_ratio:.4f} ({profitable_ratio*100:.2f}%)")
    print(f"  Expected Return per Trade: {expected_return:.4f} ({expected_return*100:.2f}%)")
    print(f"  Sharpe Ratio: {sharpe:.4f}")
    print(f"  Win Rate: {additional_metrics.get('win_rate', 0.0):.4f}")
    print(f"  Profit Factor: {additional_metrics.get('profit_factor', 0.0):.4f}")
    
    print("\nBaseline Metrics:")
    print(f"  Random Direction Accuracy: {baseline_metrics['random_direction_accuracy']:.4f}")
    print(f"  Random Trend Hit Rate: {baseline_metrics['random_trend_hit_rate']:.4f}")
    print(f"  Random Profitable Trade Ratio: {baseline_metrics['random_profitable_trade_ratio']:.4f}")
    
    print("\nComparison (Improvement over baseline):")
    if "direction_accuracy_improvement" in comparison:
        print(f"  Direction Accuracy: {comparison['direction_accuracy_improvement']*100:.2f}%")
    if "trend_hit_rate_improvement" in comparison:
        print(f"  Trend Hit Rate: {comparison['trend_hit_rate_improvement']*100:.2f}%")
    if "profitable_trade_ratio_improvement" in comparison:
        print(f"  Profitable Trade Ratio: {comparison['profitable_trade_ratio_improvement']*100:.2f}%")
    
    print(f"\nComposite Metric: {composite:.4f}")
    print(f"Overall Improvement: {comparison.get('overall_improvement', 0.0)*100:.2f}%")
    
    print("\nSimulation Results:")
    print(f"  Final Balance: ${results['simulation_results']['final_balance']:.2f}")
    print(f"  Total Profit: ${results['simulation_results']['total_profit']:.2f}")
    print(f"  ROI: {results['simulation_results']['roi']*100:.2f}%")
    print(f"  Number of Trades: {results['simulation_results']['n_trades']}")
    
    print("="*60, flush=True)
    
    # Save results
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save JSON results
        results_path = output_path / f"evaluation_results_{cutoff_time}.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {results_path}", flush=True)
        
        # Save trade log separately for easy visualization
        detailed_trades = []
        for trade in results.get("simulation_results", {}).get("trades", []):
            if isinstance(trade, dict):
                detailed_trades.append({
                    "type": trade.get("type", ""),
                    "price": trade.get("price", 0),
                    "time": trade.get("time", 0),
                    "time_formatted": format_timestamp(trade.get("time", 0)) if trade.get("time", 0) > 0 else "",
                    "confidence": trade.get("confidence", 0.0),
                    "quantity": trade.get("quantity", 0),
                    "profit": trade.get("profit", None)
                })
        
        trades_log_path = output_path / f"trades_log_{cutoff_time}.json"
        
        # Custom JSON encoder to preserve int types
        def json_encoder(obj):
            if isinstance(obj, (int, float)) and not isinstance(obj, bool):
                return obj
            return str(obj)
        
        with open(trades_log_path, "w") as f:
            json.dump({
                "trades": detailed_trades,
                "cutoff_time": cutoff_time,
                "cutoff_time_formatted": format_timestamp(cutoff_time),
                "n_trades": len(detailed_trades),
                "n_buy": len([t for t in detailed_trades if t.get("type") == "buy"]),
                "n_sell": len([t for t in detailed_trades if t.get("type") == "sell"])
            }, f, indent=2, default=json_encoder)
        print(f"Trade log saved to {trades_log_path}", flush=True)
        print(f"\nTo visualize trades, run:", flush=True)
        print(f"  python scripts/plot_trades.py --trades-log {trades_log_path}", flush=True)
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate neural network model")
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to saved model"
    )
    parser.add_argument(
        "--cutoff-time",
        type=str,
        required=True,
        help="Cutoff date (test data will be after this)"
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=24,
        help="Prediction horizon"
    )
    parser.add_argument(
        "--initial-balance",
        type=float,
        default=1000.0,
        help="Initial balance for simulation"
    )
    parser.add_argument(
        "--fees",
        type=float,
        default=0.001,
        help="Trading fee rate"
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence threshold for taking action"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Directory to save results"
    )
    
    args = parser.parse_args()
    
    # Parse cutoff time
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    print(f"Parsed cutoff date: {args.cutoff_time} -> {format_timestamp(cutoff_timestamp)}", flush=True)
    
    # Default output directory
    if not args.output_dir:
        args.output_dir = "results"
    
    evaluate_neural_model(
        model_path=args.model_path,
        cutoff_time=cutoff_timestamp,
        horizon=args.horizon,
        initial_balance=args.initial_balance,
        fees=args.fees,
        min_confidence=args.min_confidence,
        output_dir=args.output_dir
    )
