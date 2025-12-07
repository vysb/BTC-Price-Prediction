"""Generate comprehensive report with visualizations."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data


def generate_report(
    metrics: dict,
    trades_df: pd.DataFrame,
    balance_df: pd.DataFrame,
    model,
    output_dir: Path,
    period_info: dict = None
):
    """Generate comprehensive trading report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    plt.style.use("seaborn-v0_8")
    sns.set_palette("husl")
    
    # 1. Balance over time
    fig, ax = plt.subplots(figsize=(14, 6))
    balance_df["datetime"] = pd.to_datetime(balance_df["time"], unit="s")
    ax.plot(balance_df["datetime"], balance_df["total_value"], label="Portfolio Value", linewidth=2)
    ax.plot(balance_df["datetime"], balance_df["price"] * (balance_df["price"].iloc[0] / balance_df["price"].iloc[0]) * metrics["initial_value"] / balance_df["price"].iloc[0], 
            label="Buy & Hold", linestyle="--", alpha=0.7)
    ax.set_xlabel("Date")
    ax.set_ylabel("Value (USD)")
    ax.set_title("Portfolio Value Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "balance_over_time.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    # 2. Price with trade markers
    fig, ax = plt.subplots(figsize=(14, 6))
    balance_df["datetime"] = pd.to_datetime(balance_df["time"], unit="s")
    ax.plot(balance_df["datetime"], balance_df["price"], label="BTC Price", alpha=0.7, linewidth=1)
    
    if len(trades_df) > 0:
        trades_df["datetime"] = pd.to_datetime(trades_df["time"], unit="s")
        buy_trades = trades_df[trades_df["action"] == "buy"]
        sell_trades = trades_df[trades_df["action"] == "sell"]
        
        if len(buy_trades) > 0:
            ax.scatter(buy_trades["datetime"], buy_trades["price"], 
                      color="green", marker="^", s=100, label="Buy", zorder=5)
        if len(sell_trades) > 0:
            ax.scatter(sell_trades["datetime"], sell_trades["price"], 
                      color="red", marker="v", s=100, label="Sell", zorder=5)
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.set_title("BTC Price with Trade Markers")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "price_with_trades.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    # 3. Profit distribution
    if len(trades_df) > 0:
        trades_df["profit"] = trades_df["balance_after"] - trades_df["balance_before"]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(trades_df["profit"], bins=30, edgecolor="black", alpha=0.7)
        ax.axvline(0, color="red", linestyle="--", linewidth=2, label="Break Even")
        ax.set_xlabel("Profit per Trade (USD)")
        ax.set_ylabel("Frequency")
        ax.set_title("Profit Distribution per Trade")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "profit_distribution.png", dpi=300, bbox_inches="tight")
        plt.close()
    
    # 4. Feature importance
    if model:
        importance = model.get_feature_importance()
        if importance:
            sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:20]
            features, scores = zip(*sorted_features)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(range(len(features)), scores)
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels(features)
            ax.set_xlabel("Importance")
            ax.set_title("Top 20 Feature Importance")
            ax.invert_yaxis()
            plt.tight_layout()
            plt.savefig(output_dir / "feature_importance.png", dpi=300, bbox_inches="tight")
            plt.close()
    
    # 5. Metrics comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics_to_plot = {
        "ROI": metrics["roi"],
        "Buy&Hold ROI": metrics["buy_hold_roi"],
        "Sharpe Ratio": metrics["sharpe_ratio"] * 10,  # Scale for visibility
        "Win Rate": metrics["win_rate"]
    }
    ax.bar(metrics_to_plot.keys(), metrics_to_plot.values(), alpha=0.7)
    ax.set_ylabel("Value")
    ax.set_title("Key Metrics")
    ax.grid(True, alpha=0.3, axis="y")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    # Generate text report
    report_text = generate_text_report(metrics, trades_df, balance_df, model, period_info)
    
    with open(output_dir / "report.txt", "w") as f:
        f.write(report_text)
    
    print(f"Report generated in {output_dir}")


def generate_text_report(
    metrics: dict,
    trades_df: pd.DataFrame,
    balance_df: pd.DataFrame,
    model,
    period_info: dict = None
) -> str:
    """Generate text report."""
    report = []
    report.append("=" * 80)
    report.append("BTC TRADING MODEL REPORT")
    report.append("=" * 80)
    report.append("")
    
    if period_info:
        report.append(f"Period: {period_info.get('start_time')} to {period_info.get('end_time')}")
        report.append("")
    
    report.append("PERFORMANCE METRICS")
    report.append("-" * 80)
    report.append(f"Initial Value: ${metrics['initial_value']:.2f}")
    report.append(f"Final Value: ${metrics['final_value']:.2f}")
    report.append(f"Total Profit: ${metrics['total_profit']:.2f}")
    report.append(f"ROI: {metrics['roi']:.2f}%")
    report.append(f"Sharpe Ratio: {metrics['sharpe_ratio']:.4f}")
    report.append(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
    report.append(f"Total Trades: {metrics['total_trades']}")
    report.append(f"Win Rate: {metrics['win_rate']:.2f}%")
    report.append("")
    
    report.append("BENCHMARK COMPARISON")
    report.append("-" * 80)
    report.append(f"Buy & Hold Profit: ${metrics['buy_hold_profit']:.2f}")
    report.append(f"Buy & Hold ROI: {metrics['buy_hold_roi']:.2f}%")
    report.append(f"vs Buy & Hold: ${metrics['vs_buy_hold']:.2f}")
    report.append("")
    
    if model:
        importance = model.get_feature_importance()
        if importance:
            report.append("TOP 10 FEATURES")
            report.append("-" * 80)
            sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
            for i, (feature, score) in enumerate(sorted_features, 1):
                report.append(f"{i:2d}. {feature:30s} {score:.4f}")
            report.append("")
    
    report.append("=" * 80)
    
    return "\n".join(report)


if __name__ == "__main__":
    # Example usage - would be called from evaluate_trading script
    print("Report generation module loaded")
