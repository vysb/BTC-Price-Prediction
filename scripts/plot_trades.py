"""Script to plot price chart with buy/sell signals."""

import sys
import argparse
from pathlib import Path
from typing import Optional, Dict, List
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.utils import format_timestamp, parse_date_to_timestamp


def load_trades_from_log(trades_log_path: str) -> List[Dict]:
    """Load trades from log file."""
    with open(trades_log_path, 'r') as f:
        data = json.load(f)
    return data.get("trades", [])


def load_price_data(start_time: Optional[int] = None, end_time: Optional[int] = None) -> pd.DataFrame:
    """Load price data from database."""
    init_database()
    df = get_data(start_time=start_time, end_time=end_time)
    df = df.sort_values("time").reset_index(drop=True)
    return df


def plot_trades(
    trades_log_path: str,
    output_path: Optional[str] = None,
    start_time: Optional[int] = None,
    end_time: Optional[int] = None,
    price_col: str = "close"
):
    """Plot price chart with buy/sell signals.
    
    Args:
        trades_log_path: Path to trades log JSON file
        output_path: Path to save the plot (optional)
        start_time: Start timestamp for price data (optional)
        end_time: End timestamp for price data (optional)
        price_col: Column name for price
    """
    print(f"Loading trades from {trades_log_path}...", flush=True)
    trades = load_trades_from_log(trades_log_path)
    
    if len(trades) == 0:
        print("No trades found in log file", flush=True)
        return
    
    print(f"Loaded {len(trades)} trades", flush=True)
    
    # Get time range from trades (handle both int and str types)
    trade_times = []
    for t in trades:
        time_val = t.get("time", 0)
        # Convert to int if it's a string
        if isinstance(time_val, str):
            try:
                time_val = int(time_val)
            except (ValueError, TypeError):
                continue
        if isinstance(time_val, (int, float)) and time_val > 0:
            trade_times.append(int(time_val))
    
    if not trade_times:
        print("No valid trade times found", flush=True)
        return
    
    if start_time is None:
        start_time = min(trade_times) - 86400  # 1 day before first trade
    if end_time is None:
        end_time = max(trade_times) + 86400  # 1 day after last trade
    
    print(f"Loading price data from {format_timestamp(start_time)} to {format_timestamp(end_time)}...", flush=True)
    df = load_price_data(start_time=start_time, end_time=end_time)
    
    if len(df) == 0:
        print("No price data found for the specified time range", flush=True)
        return
    
    print(f"Loaded {len(df)} price records", flush=True)
    
    # Convert timestamps to datetime
    df['datetime'] = pd.to_datetime(df['time'], unit='s')
    
    # Extract buy and sell trades
    buy_trades = [t for t in trades if t.get("type") == "buy"]
    sell_trades = [t for t in trades if t.get("type") == "sell"]
    
    print(f"  Buy signals: {len(buy_trades)}", flush=True)
    print(f"  Sell signals: {len(sell_trades)}", flush=True)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Plot price
    ax.plot(df['datetime'], df[price_col], label='BTC Price', color='#1f77b4', linewidth=1.5, alpha=0.8)
    
    # Plot buy signals
    if buy_trades:
        buy_times = []
        buy_prices = []
        for t in buy_trades:
            time_val = t.get("time", 0)
            if isinstance(time_val, str):
                try:
                    time_val = int(time_val)
                except (ValueError, TypeError):
                    continue
            if isinstance(time_val, (int, float)) and time_val > 0:
                buy_times.append(datetime.fromtimestamp(int(time_val)))
                buy_prices.append(t.get("price", 0))
        ax.scatter(buy_times, buy_prices, marker='^', color='green', s=150, 
                  label=f'Buy ({len(buy_trades)})', zorder=5, edgecolors='darkgreen', linewidths=1.5)
        
        # Add annotations for buy trades with confidence
        for i, trade in enumerate(buy_trades[:20]):  # Limit to first 20 to avoid clutter
            time_val = trade.get("time", 0)
            if isinstance(time_val, str):
                try:
                    time_val = int(time_val)
                except (ValueError, TypeError):
                    continue
            if isinstance(time_val, (int, float)) and time_val > 0:
                trade_time = datetime.fromtimestamp(int(time_val))
                price = trade.get("price", 0)
                conf = trade.get("confidence", 0.0)
                ax.annotate(f'B\n{conf:.2f}', 
                           xy=(trade_time, price),
                           xytext=(5, 15), textcoords='offset points',
                           fontsize=8, color='green', alpha=0.7,
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.5))
    
    # Plot sell signals
    if sell_trades:
        sell_times = []
        sell_prices = []
        for t in sell_trades:
            time_val = t.get("time", 0)
            if isinstance(time_val, str):
                try:
                    time_val = int(time_val)
                except (ValueError, TypeError):
                    continue
            if isinstance(time_val, (int, float)) and time_val > 0:
                sell_times.append(datetime.fromtimestamp(int(time_val)))
                sell_prices.append(t.get("price", 0))
        ax.scatter(sell_times, sell_prices, marker='v', color='red', s=150,
                  label=f'Sell ({len(sell_trades)})', zorder=5, edgecolors='darkred', linewidths=1.5)
        
        # Add annotations for sell trades with profit
        for i, trade in enumerate(sell_trades[:20]):  # Limit to first 20
            time_val = trade.get("time", 0)
            if isinstance(time_val, str):
                try:
                    time_val = int(time_val)
                except (ValueError, TypeError):
                    continue
            if isinstance(time_val, (int, float)) and time_val > 0:
                trade_time = datetime.fromtimestamp(int(time_val))
                price = trade.get("price", 0)
                profit = trade.get("profit", None)
                conf = trade.get("confidence", 0.0)
                label = f'S\n{conf:.2f}'
                if profit is not None:
                    label += f'\n${profit:.0f}'
                ax.annotate(label,
                           xy=(trade_time, price),
                           xytext=(5, -20), textcoords='offset points',
                           fontsize=8, color='red', alpha=0.7,
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.5))
    
    # Draw lines connecting buy-sell pairs
    i = 0
    while i < len(trades):
        trade = trades[i]
        if trade.get("type") == "buy":
            j = i + 1
            while j < len(trades):
                next_trade = trades[j]
                if next_trade.get("type") == "sell":
                    # Convert time values
                    buy_time_val = trade.get("time", 0)
                    sell_time_val = next_trade.get("time", 0)
                    
                    # Handle string to int conversion
                    if isinstance(buy_time_val, str):
                        try:
                            buy_time_val = int(buy_time_val)
                        except (ValueError, TypeError):
                            buy_time_val = 0
                    if isinstance(sell_time_val, str):
                        try:
                            sell_time_val = int(sell_time_val)
                        except (ValueError, TypeError):
                            sell_time_val = 0
                    
                    buy_time = datetime.fromtimestamp(buy_time_val) if isinstance(buy_time_val, (int, float)) and buy_time_val > 0 else None
                    sell_time = datetime.fromtimestamp(sell_time_val) if isinstance(sell_time_val, (int, float)) and sell_time_val > 0 else None
                    buy_price = trade.get("price", 0)
                    sell_price = next_trade.get("price", 0)
                    profit = next_trade.get("profit", None)
                    
                    if buy_time and sell_time:
                        # Choose color based on profit (handle different types)
                        profit_val = profit
                        if isinstance(profit_val, str):
                            try:
                                profit_val = float(profit_val)
                            except (ValueError, TypeError):
                                profit_val = None
                        
                        is_profitable = profit_val is not None and isinstance(profit_val, (int, float)) and profit_val > 0
                        color = 'green' if is_profitable else 'red'
                        alpha = 0.3 if is_profitable else 0.2
                        ax.plot([buy_time, sell_time], [buy_price, sell_price],
                               color=color, linestyle='--', linewidth=1, alpha=alpha, zorder=1)
                    break
                j += 1
            i = j + 1 if j < len(trades) else len(trades)
        else:
            i += 1
    
    # Formatting
    ax.set_xlabel('Time', fontsize=12, fontweight='bold')
    ax.set_ylabel('Price (USD)', fontsize=12, fontweight='bold')
    ax.set_title(f'BTC Price with Trading Signals\n'
                f'Total: {len(buy_trades)} Buy, {len(sell_trades)} Sell signals', 
                fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Format x-axis dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(df) // 20)))
    plt.xticks(rotation=45, ha='right')
    
    # Add statistics text box
    if buy_trades and sell_trades:
        buy_prices_array = np.array([t["price"] for t in buy_trades])
        sell_prices_array = np.array([t["price"] for t in sell_trades])
        
        profitable = np.sum(buy_prices_array[:len(sell_prices_array)] < sell_prices_array[:len(buy_prices_array)])
        total_pairs = min(len(buy_trades), len(sell_trades))
        
        stats_text = f"Statistics:\n"
        stats_text += f"Buy signals: {len(buy_trades)}\n"
        stats_text += f"Sell signals: {len(sell_trades)}\n"
        if total_pairs > 0:
            stats_text += f"Profitable pairs: {profitable}/{total_pairs} ({profitable/total_pairs*100:.1f}%)\n"
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save or show
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Plot saved to {output_path}", flush=True)
    else:
        output_path = str(Path(trades_log_path).parent / f"trades_plot_{Path(trades_log_path).stem}.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Plot saved to {output_path}", flush=True)
    
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot price chart with buy/sell signals")
    parser.add_argument(
        "--trades-log",
        type=str,
        required=True,
        help="Path to trades log JSON file"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save the plot (default: trades_plot_{timestamp}.png in same directory)"
    )
    parser.add_argument(
        "--start-time",
        type=str,
        help="Start time for price data (YYYY-MM-DD format)"
    )
    parser.add_argument(
        "--end-time",
        type=str,
        help="End time for price data (YYYY-MM-DD format)"
    )
    
    args = parser.parse_args()
    
    start_time = parse_date_to_timestamp(args.start_time) if args.start_time else None
    end_time = parse_date_to_timestamp(args.end_time) if args.end_time else None
    
    plot_trades(
        trades_log_path=args.trades_log,
        output_path=args.output,
        start_time=start_time,
        end_time=end_time
    )
