"""Reliable metrics for evaluating trading model performance."""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List


def calculate_direction_accuracy(
    predictions: np.ndarray,
    actual_directions: np.ndarray,
    trend_strength: Optional[np.ndarray] = None
) -> float:
    """Calculate direction accuracy with trend strength weighting.
    
    Args:
        predictions: Array of predicted directions ('buy', 'sell', 'hold')
        actual_directions: Array of actual directions ('buy', 'sell', 'hold')
        trend_strength: Optional array of trend strength values for weighting
        
    Returns:
        Weighted accuracy score (0-1)
    """
    if len(predictions) != len(actual_directions):
        raise ValueError("Predictions and actual directions must have same length")
    
    correct = (predictions == actual_directions).astype(float)
    
    if trend_strength is not None and len(trend_strength) == len(correct):
        # Weight by trend strength (stronger trends get more weight)
        weights = np.abs(trend_strength) + 1.0  # Add 1 to avoid zero weights
        weighted_correct = correct * weights
        weighted_total = weights.sum()
        return weighted_correct.sum() / weighted_total if weighted_total > 0 else 0.0
    
    return correct.mean()


def calculate_trend_hit_rate(
    predictions: np.ndarray,
    actual_directions: np.ndarray,
    actual_returns: np.ndarray,
    threshold: float = 0.01
) -> float:
    """Calculate trend hit rate - percentage of correct trend predictions.
    
    Args:
        predictions: Array of predicted directions
        actual_directions: Array of actual directions
        actual_returns: Array of actual returns (for filtering significant moves)
        threshold: Minimum return to consider a significant trend
        
    Returns:
        Trend hit rate (0-1)
    """
    if len(predictions) != len(actual_directions):
        raise ValueError("Predictions and actual directions must have same length")
    
    # Filter for significant moves only
    significant_mask = np.abs(actual_returns) >= threshold
    if significant_mask.sum() == 0:
        return 0.0
    
    significant_predictions = predictions[significant_mask]
    significant_actual = actual_directions[significant_mask]
    
    # Calculate accuracy on significant moves only
    hits = (significant_predictions == significant_actual).sum()
    return hits / len(significant_predictions)


def calculate_profitable_trade_ratio(
    buy_prices: np.ndarray,
    sell_prices: np.ndarray,
    fees: float = 0.001
) -> Tuple[float, int, int]:
    """Calculate ratio of profitable trades.
    
    Args:
        buy_prices: Array of buy prices
        sell_prices: Array of corresponding sell prices (must match buy_prices length)
        fees: Trading fee rate
        
    Returns:
        Tuple of (profitable_ratio, profitable_count, total_count)
    """
    if len(buy_prices) != len(sell_prices):
        raise ValueError("Buy and sell prices must have same length")
    
    if len(buy_prices) == 0:
        return 0.0, 0, 0
    
    # Calculate profit after fees
    profits = (sell_prices - buy_prices) / buy_prices - 2 * fees
    
    profitable_mask = profits > 0
    profitable_count = profitable_mask.sum()
    total_count = len(profits)
    
    return profitable_count / total_count if total_count > 0 else 0.0, profitable_count, total_count


def calculate_expected_return_per_trade(
    buy_prices: np.ndarray,
    sell_prices: np.ndarray,
    fees: float = 0.001
) -> float:
    """Calculate expected return per trade.
    
    Args:
        buy_prices: Array of buy prices
        sell_prices: Array of corresponding sell prices
        fees: Trading fee rate
        
    Returns:
        Average return per trade (as fraction, e.g., 0.015 = 1.5%)
    """
    if len(buy_prices) == 0:
        return 0.0
    
    profits = (sell_prices - buy_prices) / buy_prices - 2 * fees
    return profits.mean()


def calculate_sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 365 * 24  # Hourly data
) -> float:
    """Calculate Sharpe ratio for risk-adjusted return.
    
    Args:
        returns: Array of returns
        risk_free_rate: Risk-free rate (default 0)
        periods_per_year: Number of periods per year for annualization
        
    Returns:
        Sharpe ratio
    """
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate / periods_per_year
    annualized_return = excess_returns.mean() * periods_per_year
    annualized_vol = returns.std() * np.sqrt(periods_per_year)
    
    if annualized_vol == 0:
        return 0.0
    
    return annualized_return / annualized_vol


def calculate_position_timing_quality(
    signal_times: np.ndarray,
    optimal_times: np.ndarray,
    prices: np.ndarray,
    time_indices: np.ndarray
) -> float:
    """Calculate quality of position timing relative to optimal entry/exit points.
    
    Args:
        signal_times: Times when signals were generated
        optimal_times: Optimal times for entry/exit (e.g., local extrema)
        prices: Price array
        time_indices: Time indices corresponding to prices
        
    Returns:
        Quality score (lower is better, 0 = perfect timing)
    """
    if len(signal_times) == 0 or len(optimal_times) == 0:
        return 1.0  # Worst possible score
    
    # Find closest optimal time for each signal
    timing_errors = []
    for signal_time in signal_times:
        # Find closest optimal time
        time_diffs = np.abs(optimal_times - signal_time)
        closest_idx = np.argmin(time_diffs)
        closest_optimal = optimal_times[closest_idx]
        
        # Calculate relative error (normalized by price volatility)
        if len(prices) > 1:
            price_volatility = np.std(prices)
            if price_volatility > 0:
                # Find price at signal time and optimal time
                signal_idx = np.searchsorted(time_indices, signal_time)
                optimal_idx = np.searchsorted(time_indices, closest_optimal)
                
                if signal_idx < len(prices) and optimal_idx < len(prices):
                    price_diff = np.abs(prices[signal_idx] - prices[optimal_idx])
                    relative_error = price_diff / price_volatility
                    timing_errors.append(relative_error)
    
    if len(timing_errors) == 0:
        return 1.0
    
    return np.mean(timing_errors)


def calculate_baseline_metrics(
    prices: pd.Series,
    returns: pd.Series,
    fees: float = 0.001,
    horizon: int = 24
) -> Dict[str, float]:
    """Calculate baseline metrics for random trading and buy-and-hold.
    
    Args:
        prices: Price series
        returns: Return series
        fees: Trading fee rate
        horizon: Prediction horizon
        
    Returns:
        Dictionary with baseline metrics
    """
    results = {}
    
    # Random trading (equal probability for buy/sell/hold)
    # Expected accuracy: 1/3 for 3 classes
    results["random_direction_accuracy"] = 1.0 / 3.0
    
    # Random trend hit rate (considering only significant moves)
    significant_moves = (np.abs(returns) >= 0.01).sum()
    total_moves = len(returns)
    if total_moves > 0:
        results["random_trend_hit_rate"] = significant_moves / total_moves / 3.0
    else:
        results["random_trend_hit_rate"] = 1.0 / 3.0
    
    # Random profitable trade ratio (approximately 45-50% with fees)
    # Assuming random trades, roughly half should be profitable before fees
    # With fees, this drops to around 45-48%
    results["random_profitable_trade_ratio"] = 0.47  # Conservative estimate
    
    # Random expected return (close to zero, slightly negative due to fees)
    results["random_expected_return_per_trade"] = -2 * fees * 0.5  # Average loss from fees
    
    # Buy-and-hold return
    if len(prices) > horizon:
        initial_price = prices.iloc[0]
        final_price = prices.iloc[-1]
        buy_hold_return = (final_price - initial_price) / initial_price
        results["buy_hold_return"] = buy_hold_return
        
        # Annualized buy-and-hold return
        periods = len(prices)
        if periods > 0:
            annualized_bh_return = (1 + buy_hold_return) ** (365 * 24 / periods) - 1
            results["buy_hold_annualized_return"] = annualized_bh_return
        else:
            results["buy_hold_annualized_return"] = 0.0
    else:
        results["buy_hold_return"] = 0.0
        results["buy_hold_annualized_return"] = 0.0
    
    # Random Sharpe ratio (close to zero)
    results["random_sharpe_ratio"] = 0.5  # Conservative baseline
    
    return results


def compare_with_baseline(
    model_metrics: Dict[str, float],
    baseline_metrics: Dict[str, float]
) -> Dict[str, float]:
    """Compare model metrics with baseline and calculate improvement.
    
    Args:
        model_metrics: Dictionary with model metrics
        baseline_metrics: Dictionary with baseline metrics
        
    Returns:
        Dictionary with comparison results including improvement percentages
    """
    comparison = {}
    
    # Key metrics to compare
    key_metrics = [
        "direction_accuracy",
        "trend_hit_rate",
        "profitable_trade_ratio",
        "expected_return_per_trade",
        "sharpe_ratio"
    ]
    
    baseline_keys = {
        "direction_accuracy": "random_direction_accuracy",
        "trend_hit_rate": "random_trend_hit_rate",
        "profitable_trade_ratio": "random_profitable_trade_ratio",
        "expected_return_per_trade": "random_expected_return_per_trade",
        "sharpe_ratio": "random_sharpe_ratio"
    }
    
    for metric in key_metrics:
        model_value = model_metrics.get(metric, 0.0)
        baseline_key = baseline_keys.get(metric, f"random_{metric}")
        baseline_value = baseline_metrics.get(baseline_key, 0.0)
        
        comparison[f"model_{metric}"] = model_value
        comparison[f"baseline_{metric}"] = baseline_value
        
        # Calculate improvement
        if baseline_value != 0:
            improvement = (model_value - baseline_value) / abs(baseline_value)
            comparison[f"{metric}_improvement"] = improvement
        elif model_value > 0:
            comparison[f"{metric}_improvement"] = float('inf')
        else:
            comparison[f"{metric}_improvement"] = 0.0
    
    # Overall improvement score (composite)
    improvements = [
        comparison.get("direction_accuracy_improvement", 0.0),
        comparison.get("trend_hit_rate_improvement", 0.0),
        comparison.get("profitable_trade_ratio_improvement", 0.0),
        comparison.get("expected_return_per_trade_improvement", 0.0),
    ]
    
    # Filter out inf and calculate average
    valid_improvements = [imp for imp in improvements if not np.isinf(imp) and not np.isnan(imp)]
    if len(valid_improvements) > 0:
        comparison["overall_improvement"] = np.mean(valid_improvements)
    else:
        comparison["overall_improvement"] = 0.0
    
    return comparison


def calculate_composite_metric(
    direction_accuracy: float,
    trend_hit_rate: float,
    profitable_trade_ratio: float,
    expected_return_per_trade: float,
    weights: Optional[Dict[str, float]] = None
) -> float:
    """Calculate composite metric for optimization.
    
    Args:
        direction_accuracy: Direction accuracy score
        trend_hit_rate: Trend hit rate score
        profitable_trade_ratio: Profitable trade ratio
        expected_return_per_trade: Expected return per trade
        weights: Optional weights for each metric (default: equal weights)
        
    Returns:
        Composite metric score
    """
    if weights is None:
        weights = {
            "direction_accuracy": 0.3,
            "trend_hit_rate": 0.3,
            "profitable_trade_ratio": 0.2,
            "expected_return_per_trade": 0.2
        }
    
    # Normalize expected_return_per_trade (scale to 0-1 range, assuming max ~5%)
    normalized_return = np.clip(expected_return_per_trade / 0.05, -1.0, 1.0)
    normalized_return = (normalized_return + 1.0) / 2.0  # Map to 0-1
    
    composite = (
        weights["direction_accuracy"] * direction_accuracy +
        weights["trend_hit_rate"] * trend_hit_rate +
        weights["profitable_trade_ratio"] * profitable_trade_ratio +
        weights["expected_return_per_trade"] * normalized_return
    )
    
    return composite


def calculate_additional_metrics(
    trades: List[Dict],
    initial_balance: float = 1000.0
) -> Dict[str, float]:
    """Calculate additional trading metrics.
    
    Args:
        trades: List of trade dictionaries with keys: 'profit', 'type', etc.
        initial_balance: Initial balance
        
    Returns:
        Dictionary with additional metrics
    """
    if not trades:
        return {
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "max_drawdown": 0.0
        }
    
    profits = [t.get("profit", 0.0) for t in trades if "profit" in t]
    
    if not profits:
        return {
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "max_drawdown": 0.0
        }
    
    profits_array = np.array(profits)
    
    # Win rate
    wins = (profits_array > 0).sum()
    win_rate = wins / len(profits_array) if len(profits_array) > 0 else 0.0
    
    # Profit factor
    total_profit = profits_array[profits_array > 0].sum()
    total_loss = abs(profits_array[profits_array < 0].sum())
    profit_factor = total_profit / total_loss if total_loss > 0 else float('inf') if total_profit > 0 else 0.0
    
    # Average win/loss
    avg_win = profits_array[profits_array > 0].mean() if (profits_array > 0).any() else 0.0
    avg_loss = profits_array[profits_array < 0].mean() if (profits_array < 0).any() else 0.0
    
    # Maximum drawdown
    cumulative = np.cumsum(profits_array)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = cumulative - running_max
    max_drawdown = abs(drawdown.min()) if len(drawdown) > 0 else 0.0
    max_drawdown_pct = max_drawdown / initial_balance if initial_balance > 0 else 0.0
    
    return {
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "max_drawdown": max_drawdown,
        "max_drawdown_pct": max_drawdown_pct
    }
