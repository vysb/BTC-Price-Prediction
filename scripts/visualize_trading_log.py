"""Visualize trading log on price chart."""

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.utils import format_timestamp


def load_trading_log(log_path: str) -> pd.DataFrame:
    """Load trading log from CSV file.
    
    Args:
        log_path: Path to CSV log file
        
    Returns:
        DataFrame with trades
    """
    df = pd.read_csv(log_path)
    return df


def visualize_trades(
    prices_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    save_path: str = None,
    title: str = "Trading Strategy Visualization"
) -> None:
    """Visualize trades on price chart.
    
    Args:
        prices_df: DataFrame with columns 'time' and 'close' (price data)
        trades_df: DataFrame with trading log (from save_trading_log)
        save_path: Path to save the plot
        title: Plot title
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[3, 1])
    
    # Plot 1: Price chart with buy/sell signals
    ax1.plot(prices_df['time'], prices_df['close'], label='BTC Price', alpha=0.7, linewidth=1.5)
    
    # Plot buy signals
    buy_trades = trades_df[trades_df['type'] == 'buy']
    if len(buy_trades) > 0:
        ax1.scatter(
            buy_trades['timestamp'],
            buy_trades['price'],
            color='green',
            marker='^',
            s=100,
            label='Buy',
            zorder=5,
            edgecolors='darkgreen',
            linewidths=1.5
        )
    
    # Plot sell signals
    sell_trades = trades_df[trades_df['type'] == 'sell']
    if len(sell_trades) > 0:
        ax1.scatter(
            sell_trades['timestamp'],
            sell_trades['price'],
            color='red',
            marker='v',
            s=100,
            label='Sell',
            zorder=5,
            edgecolors='darkred',
            linewidths=1.5
        )
    
    # Draw lines connecting buy-sell pairs
    for idx, sell_trade in sell_trades.iterrows():
        entry_time = sell_trade.get('entry_timestamp', sell_trade.get('entry_time'))
        entry_price = sell_trade.get('entry_price')
        
        if pd.notna(entry_time) and pd.notna(entry_price):
            ax1.plot(
                [entry_time, sell_trade['timestamp']],
                [entry_price, sell_trade['price']],
                color='blue' if sell_trade.get('profit', 0) > 0 else 'orange',
                alpha=0.3,
                linewidth=1,
                linestyle='--'
            )
    
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Price (USD)')
    ax1.set_title(title)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Format x-axis if timestamps
    if 'time' in prices_df.columns:
        try:
            # Try to format as dates if timestamps are reasonable
            if prices_df['time'].iloc[0] > 1e9:  # Unix timestamp
                ax1.tick_params(axis='x', rotation=45)
        except:
            pass
    
    # Plot 2: Equity curve
    if 'equity' in trades_df.columns:
        # Create equity curve from trades
        equity_data = []
        current_equity = None
        
        for idx, trade in trades_df.iterrows():
            if current_equity is None:
                current_equity = trade.get('capital_before', 0)
            
            equity_data.append({
                'timestamp': trade['timestamp'],
                'equity': trade.get('equity', current_equity)
            })
            current_equity = trade.get('equity', current_equity)
        
        if equity_data:
            equity_df = pd.DataFrame(equity_data)
            ax2.plot(equity_df['timestamp'], equity_df['equity'], label='Equity', color='purple', linewidth=2)
            ax2.axhline(y=1000, color='gray', linestyle='--', alpha=0.5, label='Initial Capital')
            ax2.set_xlabel('Time')
            ax2.set_ylabel('Equity (USD)')
            ax2.set_title('Portfolio Equity Over Time')
            ax2.legend(loc='upper left')
            ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Chart saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    """Main function to visualize trading log."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize trading log on price chart')
    parser.add_argument('--log', required=True, help='Path to trading log CSV file')
    parser.add_argument('--prices', help='Path to price data CSV (optional, will try to load from DB)')
    parser.add_argument('--output', help='Path to save the chart')
    parser.add_argument('--title', default='Trading Strategy Visualization', help='Chart title')
    
    args = parser.parse_args()
    
    # Load trading log
    print(f"📥 Loading trading log from {args.log}...")
    trades_df = load_trading_log(args.log)
    print(f"✅ Loaded {len(trades_df)} trades")
    
    # Load price data
    if args.prices:
        print(f"📥 Loading price data from {args.prices}...")
        prices_df = pd.read_csv(args.prices)
    else:
        # Try to load from database
        print("📥 Loading price data from database...")
        from app.database import get_data
        prices_df = get_data()
        if 'time' not in prices_df.columns or 'close' not in prices_df.columns:
            raise ValueError("Price data must have 'time' and 'close' columns")
    
    print(f"✅ Loaded {len(prices_df)} price records")
    
    # Visualize
    print("📊 Creating visualization...")
    visualize_trades(
        prices_df,
        trades_df,
        save_path=args.output,
        title=args.title
    )
    
    print("✅ Visualization complete!")


if __name__ == "__main__":
    main()
