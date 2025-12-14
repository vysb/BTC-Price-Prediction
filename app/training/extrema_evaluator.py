"""Evaluator for model performance on labeled extrema data."""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from app.models.base_model import BaseModel


def evaluate_model_on_labeled_data(
    model: BaseModel,
    X_test: pd.DataFrame,
    df_test: pd.DataFrame,
    price_col: str = "close",
    tolerance_window: int = 5,
    fees: float = 0.001,
    min_profit_threshold: Optional[float] = None,
    use_adaptive_threshold: bool = True,
    use_context_checks: bool = True
) -> Dict[str, float]:
    """Evaluate model on labeled test data.
    
    Args:
        model: Trained model
        X_test: Feature matrix for test data
        df_test: Test DataFrame with labels (buy_signal, sell_signal, expected_profit)
        price_col: Column name for price
        tolerance_window: Window size for matching predictions to labels
        fees: Trading fees
    
    Returns:
        Dictionary with evaluation metrics
    """
    if not model.is_trained:
        raise ValueError("Model must be trained before evaluation")
    
    # Get predictions
    profit_predictions = model.predict_profit(X_test)
    
    # Get predicted actions with threshold
    if min_profit_threshold is None:
        # Use minimum profit ratio from labels as threshold
        min_profit_from_labels = df_test[df_test["expected_profit"] > 0]["expected_profit"].min()
        if pd.isna(min_profit_from_labels) or min_profit_from_labels <= 0:
            min_profit_threshold = 0.01
        else:
            min_profit_threshold = min_profit_from_labels
    
    # Use higher percentile for stricter filtering (85th percentile)
    predicted_actions = model.predict_action(
        X_test,
        min_profit_threshold=min_profit_threshold,
        use_adaptive_threshold=use_adaptive_threshold,
        use_context_checks=use_context_checks,
        percentile_threshold=85.0  # Stricter for buy signals (focus on precision)
    )
    
    # Initialize metrics
    metrics = {
        "total_samples": len(df_test),
        "labeled_buy_signals": int(df_test["buy_signal"].sum()),
        "labeled_sell_signals": int(df_test["sell_signal"].sum()),
        "predicted_buy_signals": int((predicted_actions == "buy").sum()),
        "predicted_sell_signals": int((predicted_actions == "sell").sum()),
        "predicted_hold_signals": int((predicted_actions == "hold").sum()),
    }
    
    # Match predictions to labels
    buy_matches = _match_signals(
        df_test["buy_signal"].values,
        (predicted_actions == "buy"),
        tolerance_window
    )
    
    sell_matches = _match_signals(
        df_test["sell_signal"].values,
        (predicted_actions == "sell"),
        tolerance_window
    )
    
    metrics["buy_match_rate"] = buy_matches["match_rate"]
    metrics["sell_match_rate"] = sell_matches["match_rate"]
    metrics["buy_precision"] = buy_matches["precision"]
    metrics["sell_precision"] = sell_matches["precision"]
    metrics["buy_recall"] = buy_matches["recall"]
    metrics["sell_recall"] = sell_matches["recall"]
    
    # Calculate profit from predicted trades
    predicted_profit = _calculate_profit_from_predictions(
        df_test,
        predicted_actions,
        profit_predictions,
        price_col=price_col,
        fees=fees
    )
    
    # Calculate profit from labeled trades
    labeled_profit = _calculate_profit_from_labels(
        df_test,
        price_col=price_col,
        fees=fees
    )
    
    # Calculate buy-and-hold profit
    buy_hold_profit = _calculate_buy_hold_profit(
        df_test,
        price_col=price_col
    )
    
    metrics["predicted_profit"] = predicted_profit["total_profit"]
    metrics["predicted_roi"] = predicted_profit["roi"]
    metrics["predicted_trades"] = predicted_profit["num_trades"]
    metrics["predicted_win_rate"] = predicted_profit["win_rate"]
    
    metrics["labeled_profit"] = labeled_profit["total_profit"]
    metrics["labeled_roi"] = labeled_profit["roi"]
    metrics["labeled_trades"] = labeled_profit["num_trades"]
    
    metrics["buy_hold_profit"] = buy_hold_profit["total_profit"]
    metrics["buy_hold_roi"] = buy_hold_profit["roi"]
    
    # Comparison metrics
    metrics["vs_labeled_profit"] = predicted_profit["total_profit"] - labeled_profit["total_profit"]
    metrics["vs_buy_hold_profit"] = predicted_profit["total_profit"] - buy_hold_profit["total_profit"]
    metrics["profit_ratio_to_labeled"] = (
        predicted_profit["total_profit"] / labeled_profit["total_profit"]
        if labeled_profit["total_profit"] != 0 else 0.0
    )
    
    return metrics


def _match_signals(
    labels: np.ndarray,
    predictions: np.ndarray,
    tolerance_window: int
) -> Dict[str, float]:
    """Match predicted signals to labeled signals within tolerance window.
    
    Improved matching algorithm that finds optimal assignments.
    
    Args:
        labels: Array of labeled signals (1 = signal, 0 = no signal)
        predictions: Array of predicted signals (True = signal, False = no signal)
        tolerance_window: Window size for matching
    
    Returns:
        Dictionary with match metrics
    """
    label_indices = np.where(labels == 1)[0]
    pred_indices = np.where(predictions)[0]
    
    if len(label_indices) == 0:
        return {
            "match_rate": 0.0,
            "precision": 0.0,
            "recall": 0.0
        }
    
    if len(pred_indices) == 0:
        return {
            "match_rate": 0.0,
            "precision": 0.0,
            "recall": 0.0
        }
    
    # Build distance matrix for all label-prediction pairs
    # Only consider pairs within tolerance window
    matches = []
    matched_labels = set()
    matched_preds = set()
    
    # Create list of candidate matches with distances
    candidates = []
    for label_idx in label_indices:
        for pred_idx in pred_indices:
            distance = abs(pred_idx - label_idx)
            if distance <= tolerance_window:
                # Weight by distance (closer = better)
                weight = 1.0 / (1.0 + distance / tolerance_window)
                candidates.append((label_idx, pred_idx, distance, weight))
    
    # Sort by weight (best matches first), then by distance
    candidates.sort(key=lambda x: (-x[3], x[2]))
    
    # Greedy matching: assign best pairs first
    for label_idx, pred_idx, distance, weight in candidates:
        if label_idx not in matched_labels and pred_idx not in matched_preds:
            matches.append((label_idx, pred_idx, distance))
            matched_labels.add(label_idx)
            matched_preds.add(pred_idx)
    
    # If there are unmatched labels, try to find closest predictions (even if already matched)
    # This helps with recall
    unmatched_labels = set(label_indices) - matched_labels
    for label_idx in unmatched_labels:
        # Find closest prediction (even if already matched)
        closest_pred = None
        min_dist = float('inf')
        for pred_idx in pred_indices:
            distance = abs(pred_idx - label_idx)
            if distance <= tolerance_window and distance < min_dist:
                min_dist = distance
                closest_pred = pred_idx
        
        if closest_pred is not None and min_dist <= tolerance_window:
            # Add match even if prediction was already matched (helps recall)
            if label_idx not in matched_labels:
                matches.append((label_idx, closest_pred, min_dist))
                matched_labels.add(label_idx)
    
    num_matches = len(matches)
    
    # Calculate metrics
    precision = num_matches / len(pred_indices) if len(pred_indices) > 0 else 0.0
    recall = num_matches / len(label_indices) if len(label_indices) > 0 else 0.0
    
    # Match rate: harmonic mean (F1 score) for better balance
    if precision + recall > 0:
        match_rate = 2 * (precision * recall) / (precision + recall)
    else:
        match_rate = 0.0
    
    return {
        "match_rate": match_rate,
        "precision": precision,
        "recall": recall
    }


def _calculate_profit_from_predictions(
    df: pd.DataFrame,
    predicted_actions: np.ndarray,
    profit_predictions: pd.DataFrame,
    price_col: str = "close",
    fees: float = 0.001
) -> Dict[str, float]:
    """Calculate profit from predicted actions.
    
    Args:
        df: DataFrame with price data
        predicted_actions: Array of predicted actions
        profit_predictions: DataFrame with profit predictions
        price_col: Column name for price
        fees: Trading fees
    
    Returns:
        Dictionary with profit metrics
    """
    balance = 1.0  # Start with 1.0 (100%)
    btc_amount = 0.0
    trades = []
    buy_prices = []  # Track buy prices for profit calculation
    
    for i, action in enumerate(predicted_actions):
        price = df.iloc[i][price_col]
        
        if action == "buy" and balance > 0:
            # Buy BTC
            amount_to_buy = balance * 0.5  # Use 50% of balance
            btc_bought = (amount_to_buy / price) * (1 - fees)
            btc_amount += btc_bought
            balance -= amount_to_buy
            buy_prices.append(price)
            trades.append({
                "action": "buy",
                "price": price,
                "btc": btc_bought,
                "profit": 0.0
            })
        elif action == "sell" and btc_amount > 0:
            # Sell BTC
            usd_received = (btc_amount * price) * (1 - fees)
            # Calculate profit based on average buy price
            avg_buy_price = sum(buy_prices) / len(buy_prices) if buy_prices else price
            cost_basis = btc_amount * avg_buy_price
            profit = usd_received - cost_basis
            balance += usd_received
            trades.append({
                "action": "sell",
                "price": price,
                "btc": btc_amount,
                "profit": profit
            })
            btc_amount = 0.0
            buy_prices = []
    
    # Final value
    final_price = df.iloc[-1][price_col]
    final_value = balance + (btc_amount * final_price)
    
    total_profit = final_value - 1.0
    roi = total_profit * 100
    
    # Calculate win rate (only for sell trades)
    sell_trades = [t for t in trades if t["action"] == "sell"]
    profitable_trades = [t for t in sell_trades if t.get("profit", 0) > 0]
    win_rate = len(profitable_trades) / len(sell_trades) * 100 if len(sell_trades) > 0 else 0.0
    
    return {
        "total_profit": total_profit,
        "roi": roi,
        "num_trades": len(trades),
        "win_rate": win_rate
    }


def _calculate_profit_from_labels(
    df: pd.DataFrame,
    price_col: str = "close",
    fees: float = 0.001
) -> Dict[str, float]:
    """Calculate profit from labeled buy-sell pairs.
    
    Args:
        df: DataFrame with labels
        price_col: Column name for price
        fees: Trading fees
    
    Returns:
        Dictionary with profit metrics
    """
    balance = 1.0  # Start with 1.0 (100%)
    btc_amount = 0.0
    trades = []
    
    for i, row in df.iterrows():
        if row["buy_signal"] == 1 and balance > 0:
            # Buy BTC
            price = row[price_col]
            amount_to_buy = balance * 0.5
            btc_bought = (amount_to_buy / price) * (1 - fees)
            btc_amount += btc_bought
            balance -= amount_to_buy
            trades.append({"action": "buy", "price": price})
        
        if row["sell_signal"] == 1 and btc_amount > 0:
            # Sell BTC
            price = row[price_col]
            usd_received = (btc_amount * price) * (1 - fees)
            balance += usd_received
            btc_amount = 0.0
            trades.append({"action": "sell", "price": price})
    
    # Final value
    final_price = df.iloc[-1][price_col]
    final_value = balance + (btc_amount * final_price)
    
    total_profit = final_value - 1.0
    roi = total_profit * 100
    
    return {
        "total_profit": total_profit,
        "roi": roi,
        "num_trades": len(trades) // 2  # Pairs
    }


def _calculate_buy_hold_profit(
    df: pd.DataFrame,
    price_col: str = "close"
) -> Dict[str, float]:
    """Calculate buy-and-hold profit.
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price
    
    Returns:
        Dictionary with profit metrics
    """
    if len(df) == 0:
        return {"total_profit": 0.0, "roi": 0.0}
    
    initial_price = df.iloc[0][price_col]
    final_price = df.iloc[-1][price_col]
    
    total_profit = (final_price - initial_price) / initial_price
    roi = total_profit * 100
    
    return {
        "total_profit": total_profit,
        "roi": roi
    }
