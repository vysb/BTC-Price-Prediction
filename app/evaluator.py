"""Model evaluation module."""

from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_price_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    forecast_horizons: list = [1, 24, 168]
) -> Dict[str, Dict[str, float]]:
    """Evaluate price prediction model.
    
    Args:
        y_true: True price values (n_samples, n_horizons)
        y_pred: Predicted price values (n_samples, n_horizons)
        forecast_horizons: List of forecast horizons
        
    Returns:
        Dictionary with metrics for each horizon
    """
    results = {}
    
    for i, horizon in enumerate(forecast_horizons):
        y_true_h = y_true[:, i]
        y_pred_h = y_pred[:, i]
        
        # Remove NaN values
        mask = ~(np.isnan(y_true_h) | np.isnan(y_pred_h))
        y_true_h = y_true_h[mask]
        y_pred_h = y_pred_h[mask]
        
        if len(y_true_h) == 0:
            continue
        
        mae = mean_absolute_error(y_true_h, y_pred_h)
        rmse = np.sqrt(mean_squared_error(y_true_h, y_pred_h))
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true_h - y_pred_h) / (y_true_h + 1e-8))) * 100
        
        # R² score
        r2 = r2_score(y_true_h, y_pred_h)
        
        # Direction accuracy (percentage of correct direction predictions)
        direction_true = np.diff(y_true_h) > 0
        direction_pred = np.diff(y_pred_h) > 0
        direction_accuracy = accuracy_score(direction_true, direction_pred) * 100
        
        results[f'{horizon}h'] = {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'direction_accuracy': direction_accuracy
        }
    
    return results


def evaluate_trend_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    forecast_horizons: list = [1, 24, 168],
    threshold: float = 0.5
) -> Dict[str, Dict[str, float]]:
    """Evaluate trend prediction model.
    
    Args:
        y_true: True trend values (n_samples, n_horizons) - 0 or 1
        y_pred: Predicted trend probabilities (n_samples, n_horizons)
        forecast_horizons: List of forecast horizons
        threshold: Threshold for binary classification
        
    Returns:
        Dictionary with metrics for each horizon
    """
    results = {}
    
    for i, horizon in enumerate(forecast_horizons):
        y_true_h = y_true[:, i]
        y_pred_h = y_pred[:, i]
        
        # Remove NaN values
        mask = ~(np.isnan(y_true_h) | np.isnan(y_pred_h))
        y_true_h = y_true_h[mask].astype(int)
        y_pred_h = y_pred_h[mask]
        
        if len(y_true_h) == 0:
            continue
        
        # Convert probabilities to binary predictions
        y_pred_binary = (y_pred_h >= threshold).astype(int)
        
        accuracy = accuracy_score(y_true_h, y_pred_binary) * 100
        precision = precision_score(y_true_h, y_pred_binary, zero_division=0) * 100
        recall = recall_score(y_true_h, y_pred_binary, zero_division=0) * 100
        f1 = f1_score(y_true_h, y_pred_binary, zero_division=0) * 100
        
        # Confusion matrix
        cm = confusion_matrix(y_true_h, y_pred_binary)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        results[f'{horizon}h'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positive': int(tp),
            'true_negative': int(tn),
            'false_positive': int(fp),
            'false_negative': int(fn)
        }
    
    return results


def plot_price_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    forecast_horizons: list = [1, 24, 168],
    save_path: str = None
) -> None:
    """Plot price predictions vs actual values.
    
    Args:
        y_true: True price values
        y_pred: Predicted price values
        forecast_horizons: List of forecast horizons
        save_path: Path to save the plot
    """
    n_horizons = len(forecast_horizons)
    fig, axes = plt.subplots(n_horizons, 1, figsize=(12, 4 * n_horizons))
    
    if n_horizons == 1:
        axes = [axes]
    
    for i, horizon in enumerate(forecast_horizons):
        ax = axes[i]
        y_true_h = y_true[:, i]
        y_pred_h = y_pred[:, i]
        
        # Remove NaN values
        mask = ~(np.isnan(y_true_h) | np.isnan(y_pred_h))
        y_true_h = y_true_h[mask]
        y_pred_h = y_pred_h[mask]
        
        # Plot
        ax.plot(y_true_h, label='Actual', alpha=0.7)
        ax.plot(y_pred_h, label='Predicted', alpha=0.7)
        ax.set_title(f'Price Prediction - {horizon}h Horizon')
        ax.set_xlabel('Sample')
        ax.set_ylabel('Price')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_trend_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    forecast_horizons: list = [1, 24, 168],
    threshold: float = 0.5,
    save_path: str = None
) -> None:
    """Plot trend predictions vs actual values.
    
    Args:
        y_true: True trend values
        y_pred: Predicted trend probabilities
        forecast_horizons: List of forecast horizons
        threshold: Threshold for binary classification
        save_path: Path to save the plot
    """
    n_horizons = len(forecast_horizons)
    fig, axes = plt.subplots(n_horizons, 1, figsize=(12, 4 * n_horizons))
    
    if n_horizons == 1:
        axes = [axes]
    
    for i, horizon in enumerate(forecast_horizons):
        ax = axes[i]
        y_true_h = y_true[:, i]
        y_pred_h = y_pred[:, i]
        
        # Remove NaN values
        mask = ~(np.isnan(y_true_h) | np.isnan(y_pred_h))
        y_true_h = y_true_h[mask]
        y_pred_h = y_pred_h[mask]
        
        # Convert probabilities to binary
        y_pred_binary = (y_pred_h >= threshold).astype(int)
        
        # Plot
        ax.plot(y_true_h, label='Actual', marker='o', markersize=3, alpha=0.7)
        ax.plot(y_pred_binary, label='Predicted', marker='s', markersize=3, alpha=0.7)
        ax.plot(y_pred_h, label='Probability', alpha=0.5, linestyle='--')
        ax.axhline(y=threshold, color='r', linestyle='--', alpha=0.3, label='Threshold')
        ax.set_title(f'Trend Prediction - {horizon}h Horizon')
        ax.set_xlabel('Sample')
        ax.set_ylabel('Trend (0=Down, 1=Up)')
        ax.set_ylim(-0.1, 1.1)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def print_evaluation_results(
    price_metrics: Dict[str, Dict[str, float]],
    trend_metrics: Dict[str, Dict[str, float]],
    forecast_horizons: list = [1, 24, 168]
) -> None:
    """Print evaluation results in a formatted way.
    
    Args:
        price_metrics: Price prediction metrics
        trend_metrics: Trend prediction metrics
        forecast_horizons: List of forecast horizons
    """
    print("\n" + "=" * 80)
    print("MODEL EVALUATION RESULTS")
    print("=" * 80)
    
    # Price prediction results
    print("\n📊 PRICE PREDICTION METRICS:")
    print("-" * 80)
    print(f"{'Horizon':<15} {'MAE':<15} {'RMSE':<15} {'MAPE (%)':<15} {'R²':<15} {'Dir. Acc. (%)':<15}")
    print("-" * 80)
    
    for horizon in forecast_horizons:
        key = f'{horizon}h'
        if key in price_metrics:
            m = price_metrics[key]
            print(
                f"{key:<15} "
                f"{m['mae']:<15.2f} "
                f"{m['rmse']:<15.2f} "
                f"{m['mape']:<15.2f} "
                f"{m['r2']:<15.4f} "
                f"{m['direction_accuracy']:<15.2f}"
            )
    
    # Trend prediction results
    print("\n📈 TREND PREDICTION METRICS:")
    print("-" * 80)
    print(
        f"{'Horizon':<15} {'Accuracy (%)':<15} {'Precision (%)':<15} "
        f"{'Recall (%)':<15} {'F1 (%)':<15}"
    )
    print("-" * 80)
    
    for horizon in forecast_horizons:
        key = f'{horizon}h'
        if key in trend_metrics:
            m = trend_metrics[key]
            print(
                f"{key:<15} "
                f"{m['accuracy']:<15.2f} "
                f"{m['precision']:<15.2f} "
                f"{m['recall']:<15.2f} "
                f"{m['f1']:<15.2f}"
            )
    
    print("\n" + "=" * 80)


def generate_trading_signals(
    price_predictions: np.ndarray,
    trend_predictions: np.ndarray,
    current_prices: np.ndarray,
    min_price_change_pct: float = 1.0,
    min_confidence: float = 0.6
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate buy/sell signals from predictions.
    
    Args:
        price_predictions: Predicted future prices (n_samples,)
        trend_predictions: Predicted trend probabilities (n_samples,)
        current_prices: Current prices at decision time (n_samples,)
        min_price_change_pct: Minimum expected price change % to trigger signal
        min_confidence: Minimum confidence threshold for trend prediction
        
    Returns:
        Tuple of (buy_signals, sell_signals) - arrays of 0/1
    """
    # Calculate expected price change
    price_change_pct = ((price_predictions - current_prices) / current_prices) * 100
    
    # Buy signal: predicted price increase > threshold AND high confidence in uptrend
    buy_signals = (
        (price_change_pct > min_price_change_pct) & 
        (trend_predictions >= min_confidence)
    ).astype(int)
    
    # Sell signal: predicted price decrease > threshold AND high confidence in downtrend
    sell_signals = (
        (price_change_pct < -min_price_change_pct) & 
        (trend_predictions <= (1 - min_confidence))
    ).astype(int)
    
    return buy_signals, sell_signals


def simulate_trading_simple(
    current_prices: np.ndarray,  # Цены в момент покупки
    future_prices: np.ndarray,   # Фактические будущие цены (для продажи)
    buy_signals: np.ndarray,
    sell_signals: np.ndarray,
    timestamps: Optional[np.ndarray] = None,  # Timestamps for logging
    initial_capital: float = 1000.0,
    fixed_trade_amount: float = 100.0,  # Фиксированная сумма покупки
    transaction_cost: float = 0.001  # 0.1% per transaction
) -> Dict:
    """Simplified trading simulation with fixed trade amount.
    
    Args:
        current_prices: Prices at buy time (n_samples,)
        future_prices: Actual future prices at sell time (n_samples,)
        buy_signals: Buy signals (n_samples,) - 1 when to buy
        sell_signals: Sell signals (n_samples,) - 1 when to sell
        timestamps: Optional timestamps for each sample (for logging)
        initial_capital: Starting capital (default: $1000)
        fixed_trade_amount: Fixed amount per trade (default: $100)
        transaction_cost: Transaction cost as fraction (default: 0.1%)
        
    Returns:
        Dictionary with trading metrics and detailed trade log
    """
    capital = initial_capital
    positions = []  # List of positions: [{'amount': coins, 'entry_price': price, 'entry_time': i}]
    trades = []
    equity_curve = [initial_capital]
    
    for i in range(len(current_prices)):
        buy_price = current_prices[i]      # Цена ПОКУПКИ (текущая)
        sell_price = future_prices[i]     # Цена ПРОДАЖИ (будущая)
        timestamp = timestamps[i] if timestamps is not None else i
        
        # Calculate current equity (capital + value of all positions)
        positions_value = sum(
            pos['amount'] * sell_price for pos in positions
        )
        current_equity = capital + positions_value
        equity_curve.append(current_equity)
        
        # Buy signal - buy fixed amount worth of coins
        if buy_signals[i] == 1:
            # Calculate coins to buy (fixed USD amount)
            trade_cost = fixed_trade_amount * (1 + transaction_cost)
            coins_bought = fixed_trade_amount / buy_price
            
            # Allow negative balance (going into debt)
            capital -= trade_cost
            
            positions.append({
                'amount': coins_bought,
                'entry_price': buy_price,
                'entry_time': i,
                'entry_timestamp': timestamp
            })
            
            trades.append({
                'timestamp': timestamp,
                'time_index': i,
                'type': 'buy',
                'price': buy_price,
                'amount_usd': fixed_trade_amount,
                'coins': coins_bought,
                'capital_before': capital + trade_cost,
                'capital_after': capital,
                'equity': current_equity,
                'positions_count': len(positions)
            })
        
        # Sell signal - sell all positions
        if sell_signals[i] == 1 and len(positions) > 0:
            for pos in positions:
                coins = pos['amount']
                entry_price = pos['entry_price']
                entry_time = pos['entry_time']
                entry_timestamp = pos.get('entry_timestamp', entry_time)
                
                # Sell at future price
                revenue = (coins * sell_price) * (1 - transaction_cost)
                capital += revenue
                
                profit = revenue - (coins * fixed_trade_amount)  # Profit vs invested amount
                profit_pct = ((sell_price - entry_price) / entry_price) * 100
                holding_period = i - entry_time
                
                trades.append({
                    'timestamp': timestamp,
                    'time_index': i,
                    'type': 'sell',
                    'price': sell_price,
                    'entry_price': entry_price,
                    'entry_time': entry_time,
                    'entry_timestamp': entry_timestamp,
                    'amount_usd': coins * sell_price,
                    'coins': coins,
                    'profit': profit,
                    'profit_pct': profit_pct,
                    'holding_period': holding_period,
                    'capital_before': capital - revenue,
                    'capital_after': capital,
                    'equity': current_equity,
                    'positions_count': len(positions) - 1
                })
            
            positions = []  # Clear all positions
    
    # Close all remaining positions at the end
    if len(positions) > 0:
        final_price = future_prices[-1]
        final_timestamp = timestamps[-1] if timestamps is not None else len(current_prices) - 1
        
        for pos in positions:
            coins = pos['amount']
            entry_price = pos['entry_price']
            entry_time = pos['entry_time']
            entry_timestamp = pos.get('entry_timestamp', entry_time)
            
            revenue = (coins * final_price) * (1 - transaction_cost)
            capital += revenue
            
            profit = revenue - (coins * fixed_trade_amount)
            profit_pct = ((final_price - entry_price) / entry_price) * 100
            holding_period = len(current_prices) - 1 - entry_time
            
            trades.append({
                'timestamp': final_timestamp,
                'time_index': len(current_prices) - 1,
                'type': 'sell',
                'price': final_price,
                'entry_price': entry_price,
                'entry_time': entry_time,
                'entry_timestamp': entry_timestamp,
                'amount_usd': coins * final_price,
                'coins': coins,
                'profit': profit,
                'profit_pct': profit_pct,
                'holding_period': holding_period,
                'capital_before': capital - revenue,
                'capital_after': capital,
                'equity': capital,
                'positions_count': 0,
                'note': 'forced_close'
            })
    
    # Calculate metrics
    final_equity = capital
    total_return = ((final_equity - initial_capital) / initial_capital) * 100
    
    # Win rate (based on sell trades)
    sell_trades = [t for t in trades if t['type'] == 'sell']
    profitable_trades = [t for t in sell_trades if t.get('profit', 0) > 0]
    win_rate = (len(profitable_trades) / len(sell_trades) * 100) if len(sell_trades) > 0 else 0
    
    # Average profit/loss
    profits = [t.get('profit', 0) for t in sell_trades]
    avg_profit = np.mean(profits) if profits else 0
    avg_profit_pct = np.mean([t.get('profit_pct', 0) for t in sell_trades]) if sell_trades else 0
    
    # Maximum drawdown
    equity_array = np.array(equity_curve)
    running_max = np.maximum.accumulate(equity_array)
    drawdown = (equity_array - running_max) / running_max * 100
    max_drawdown = np.min(drawdown) if len(drawdown) > 0 else 0
    
    # Sharpe ratio
    returns = np.diff(equity_array) / (equity_array[:-1] + 1e-8) * 100
    sharpe_ratio = (np.mean(returns) / (np.std(returns) + 1e-8)) * np.sqrt(252) if len(returns) > 0 else 0
    
    # Profit factor
    total_profit = sum([t.get('profit', 0) for t in sell_trades if t.get('profit', 0) > 0])
    total_loss = abs(sum([t.get('profit', 0) for t in sell_trades if t.get('profit', 0) < 0]))
    profit_factor = total_profit / (total_loss + 1e-8)
    
    # Timing accuracy
    buy_trades = [t for t in trades if t['type'] == 'buy']
    buy_timing_accuracy = 0
    if len(buy_trades) > 0:
        # Check if price increased after buy
        correct_buys = sum(
            1 for t in buy_trades 
            if t['time_index'] < len(future_prices) and future_prices[t['time_index']] > t['price']
        )
        buy_timing_accuracy = (correct_buys / len(buy_trades)) * 100
    
    sell_timing_accuracy = 0
    if len(sell_trades) > 0:
        # Check if price decreased after sell
        correct_sells = sum(
            1 for t in sell_trades 
            if t['time_index'] < len(future_prices) and future_prices[t['time_index']] < t['price']
        )
        sell_timing_accuracy = (correct_sells / len(sell_trades)) * 100 if len(sell_trades) > 0 else 0
    
    return {
        'initial_capital': initial_capital,
        'final_equity': final_equity,
        'total_return': total_return,
        'total_trades': len(trades),
        'buy_trades': len(buy_trades),
        'sell_trades': len(sell_trades),
        'win_rate': win_rate,
        'avg_profit': avg_profit,
        'avg_profit_pct': avg_profit_pct,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe_ratio,
        'profit_factor': profit_factor,
        'buy_timing_accuracy': buy_timing_accuracy,
        'sell_timing_accuracy': sell_timing_accuracy,
        'avg_timing_accuracy': (buy_timing_accuracy + sell_timing_accuracy) / 2,
        'equity_curve': equity_array,
        'trades': trades  # Detailed log of all trades
    }


def save_trading_log(
    trading_metrics: Dict,
    output_path: str,
    format: str = 'csv'
) -> None:
    """Save detailed trading log to file.
    
    Args:
        trading_metrics: Dictionary with trading metrics (from simulate_trading_simple)
        output_path: Path to save the log file
        format: File format ('csv' or 'json')
    """
    trades = trading_metrics.get('trades', [])
    
    if format == 'csv':
        df = pd.DataFrame(trades)
        df.to_csv(output_path, index=False)
        print(f"✅ Trading log saved to {output_path} ({len(trades)} trades)")
    elif format == 'json':
        import json
        with open(output_path, 'w') as f:
            json.dump({
                'summary': {
                    'initial_capital': trading_metrics['initial_capital'],
                    'final_equity': trading_metrics['final_equity'],
                    'total_return': trading_metrics['total_return'],
                    'total_trades': trading_metrics['total_trades'],
                    'win_rate': trading_metrics['win_rate']
                },
                'trades': trades
            }, f, indent=2, default=str)
        print(f"✅ Trading log saved to {output_path} ({len(trades)} trades)")
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'csv' or 'json'")


def evaluate_trading_strategy(
    current_prices: np.ndarray,
    y_true_prices: np.ndarray,
    y_pred_prices: np.ndarray,
    y_true_trends: np.ndarray,
    y_pred_trends: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    forecast_horizon: int = 24,
    min_price_change_pct: float = 1.0,
    min_confidence: float = 0.6,
    initial_capital: float = 1000.0,
    fixed_trade_amount: float = 100.0,
    save_log_path: Optional[str] = None
) -> Dict:
    """Evaluate trading strategy based on predictions.
    
    Args:
        current_prices: Current prices at decision time (n_samples,)
        y_true_prices: Actual future prices (n_samples,)
        y_pred_prices: Predicted prices (n_samples,)
        y_true_trends: Actual trends (n_samples,) - 0 or 1
        y_pred_trends: Predicted trend probabilities (n_samples,)
        timestamps: Optional timestamps for logging
        forecast_horizon: Forecast horizon in hours
        min_price_change_pct: Minimum price change % to trigger signal
        min_confidence: Minimum confidence for trend prediction
        initial_capital: Starting capital (default: $1000)
        fixed_trade_amount: Fixed amount per trade (default: $100)
        save_log_path: Optional path to save detailed trade log
        
    Returns:
        Dictionary with trading evaluation metrics
    """
    # Generate trading signals
    buy_signals, sell_signals = generate_trading_signals(
        y_pred_prices,
        y_pred_trends,
        current_prices,
        min_price_change_pct=min_price_change_pct,
        min_confidence=min_confidence
    )
    
    # Simulate trading
    trading_results = simulate_trading_simple(
        current_prices,
        y_true_prices,
        buy_signals,
        sell_signals,
        timestamps=timestamps,
        initial_capital=initial_capital,
        fixed_trade_amount=fixed_trade_amount
    )
    
    # Save log if path provided
    if save_log_path:
        save_trading_log(trading_results, save_log_path)
    
    return trading_results


def print_trading_metrics(
    trading_metrics: Dict,
    forecast_horizon: int = 24
) -> None:
    """Print trading strategy metrics in a formatted way.
    
    Args:
        trading_metrics: Dictionary with trading metrics
        forecast_horizon: Forecast horizon in hours
    """
    print("\n" + "=" * 80)
    print(f"TRADING STRATEGY EVALUATION ({forecast_horizon}h horizon)")
    print("=" * 80)
    
    print("\n💰 FINANCIAL METRICS:")
    print("-" * 80)
    print(f"  Initial Capital: ${trading_metrics['initial_capital']:,.2f}")
    print(f"  Final Equity: ${trading_metrics['final_equity']:,.2f}")
    print(f"  Total Return: {trading_metrics['total_return']:.2f}%")
    print(f"  Maximum Drawdown: {trading_metrics['max_drawdown']:.2f}%")
    print(f"  Sharpe Ratio: {trading_metrics['sharpe_ratio']:.2f}")
    print(f"  Profit Factor: {trading_metrics['profit_factor']:.2f}")
    
    print("\n📊 TRADING PERFORMANCE:")
    print("-" * 80)
    print(f"  Total Trades: {trading_metrics['total_trades']}")
    print(f"  Buy Trades: {trading_metrics['buy_trades']}")
    print(f"  Sell Trades: {trading_metrics['sell_trades']}")
    print(f"  Win Rate: {trading_metrics['win_rate']:.2f}%")
    print(f"  Average Profit per Trade: ${trading_metrics['avg_profit']:.2f}")
    print(f"  Average Profit % per Trade: {trading_metrics['avg_profit_pct']:.2f}%")
    
    print("\n⏰ TIMING ACCURACY:")
    print("-" * 80)
    print(f"  Buy Timing Accuracy: {trading_metrics['buy_timing_accuracy']:.2f}%")
    print(f"  Sell Timing Accuracy: {trading_metrics['sell_timing_accuracy']:.2f}%")
    print(f"  Average Timing Accuracy: {trading_metrics['avg_timing_accuracy']:.2f}%")
    
    print("\n💡 INTERPRETATION:")
    print("-" * 80)
    print("  ✅ Good metrics:")
    print("     - Total Return > 0%: Strategy is profitable")
    print("     - Win Rate > 50%: More winning trades than losing")
    print("     - Sharpe Ratio > 1.0: Good risk-adjusted returns")
    print("     - Profit Factor > 1.5: Profits exceed losses significantly")
    print("     - Timing Accuracy > 60%: Good prediction of entry/exit points")
    print("     - Max Drawdown < -20%: Acceptable risk level")
    
    print("\n" + "=" * 80)
