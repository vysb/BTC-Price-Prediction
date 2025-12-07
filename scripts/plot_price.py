"""Plot BTC price with training and data intervals."""

import sys
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.utils import parse_date_to_timestamp, format_timestamp


def plot_price_chart(
    cutoff_time: int = None,
    start_time: int = None,
    end_time: int = None,
    output_path: str = None
):
    """Plot BTC price chart with training intervals.
    
    Args:
        cutoff_time: Timestamp for training cutoff (if None, shows all data)
        start_time: Start time for data range (if None, uses all)
        end_time: End time for data range (if None, uses all)
        output_path: Path to save chart (if None, displays)
    """
    init_database()
    
    # Load data
    df = get_data(start_time=start_time, end_time=end_time)
    df = df.sort_values("time").reset_index(drop=True)
    
    if len(df) == 0:
        print("No data found")
        return
    
    # Convert time to datetime
    df["datetime"] = pd.to_datetime(df["time"], unit="s")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Plot price
    ax.plot(df["datetime"], df["close"], label="BTC Price", linewidth=1.5, alpha=0.8, color="#f7931a")
    
    # Mark training cutoff if provided
    if cutoff_time:
        cutoff_datetime = pd.to_datetime(cutoff_time, unit="s")
        if df["datetime"].min() <= cutoff_datetime <= df["datetime"].max():
            ax.axvline(cutoff_datetime, color="red", linestyle="--", linewidth=2, 
                      label=f"Training Cutoff: {format_timestamp(cutoff_time)}")
            
            # Shade training period
            train_data = df[df["time"] <= cutoff_time]
            if len(train_data) > 0:
                ax.axvspan(df["datetime"].min(), cutoff_datetime, 
                          alpha=0.2, color="green", label="Training Data")
            
            # Shade trading period
            trade_data = df[df["time"] > cutoff_time]
            if len(trade_data) > 0:
                ax.axvspan(cutoff_datetime, df["datetime"].max(), 
                          alpha=0.2, color="orange", label="Trading/Test Data")
    
    # Formatting
    ax.set_xlabel("Date (UTC)", fontsize=12)
    ax.set_ylabel("Price (USD)", fontsize=12)
    ax.set_title("BTC Price Chart with Training Intervals", fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Add text annotations
    info_text = []
    info_text.append(f"Data Range: {format_timestamp(df['time'].min())} to {format_timestamp(df['time'].max())}")
    info_text.append(f"Total Records: {len(df)}")
    info_text.append(f"Price Range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    
    if cutoff_time:
        train_count = len(df[df["time"] <= cutoff_time])
        test_count = len(df[df["time"] > cutoff_time])
        info_text.append(f"Training Records: {train_count}")
        info_text.append(f"Test Records: {test_count}")
    
    # Add info box
    textstr = "\n".join(info_text)
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment="top", bbox=props)
    
    # Rotate x-axis labels
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    
    # Save or display
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Chart saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot BTC price chart with training intervals")
    parser.add_argument("--cutoff-time", type=str, 
                       help="Training cutoff date (supports: YYYY-MM-DD, timestamp, or various date formats)")
    parser.add_argument("--start-time", type=str,
                       help="Start date for data range")
    parser.add_argument("--end-time", type=str,
                       help="End date for data range")
    parser.add_argument("--output", type=str,
                       help="Output path for chart (if not specified, displays)")
    
    args = parser.parse_args()
    
    # Parse dates
    cutoff_timestamp = None
    if args.cutoff_time:
        cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
        print(f"Training cutoff: {format_timestamp(cutoff_timestamp)}")
    
    start_timestamp = None
    if args.start_time:
        start_timestamp = parse_date_to_timestamp(args.start_time)
        print(f"Start date: {format_timestamp(start_timestamp)}")
    
    end_timestamp = None
    if args.end_time:
        end_timestamp = parse_date_to_timestamp(args.end_time)
        print(f"End date: {format_timestamp(end_timestamp)}")
    
    plot_price_chart(
        cutoff_time=cutoff_timestamp,
        start_time=start_timestamp,
        end_time=end_timestamp,
        output_path=args.output
    )
