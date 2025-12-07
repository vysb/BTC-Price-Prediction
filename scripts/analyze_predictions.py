"""Analyze model predictions to understand trading performance."""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering import prepare_features, get_feature_columns
from app.models.xgboost_model import XGBoostProfitModel
from app.training.incremental_trainer import IncrementalTrainer
from app.utils import parse_date_to_timestamp, format_timestamp


def analyze_predictions(
    cutoff_time: int,
    model_type: str = "xgboost",
    horizon: int = 24,
    sample_size: int = 100
):
    """Analyze model predictions vs actual outcomes."""
    init_database()
    
    # Load data
    df = get_data()
    df = df.sort_values("time").reset_index(drop=True)
    
    cutoff_idx = df[df["time"] <= cutoff_time].index[-1] if len(df[df["time"] <= cutoff_time]) > 0 else 0
    
    print(f"Analyzing predictions for cutoff: {format_timestamp(cutoff_time)}")
    print(f"Training on {cutoff_idx + 1} samples, analyzing next {sample_size} samples\n")
    
    # Prepare features
    df = prepare_features(df, include_targets=False, horizon=horizon)
    feature_cols = get_feature_columns(df)
    X_full = df[feature_cols]
    
    # Create and train model
    model = XGBoostProfitModel(n_estimators=100, max_depth=6)
    trainer = IncrementalTrainer(model, horizon=horizon)
    trainer.train_initial(X_full, df, cutoff_idx)
    
    # Analyze predictions on test data
    test_start = cutoff_idx + 1
    test_end = min(test_start + sample_size, len(df))
    
    predictions = []
    actuals = []
    
    for idx in range(test_start, test_end):
        current_price = df.iloc[idx]["close"]
        current_time = df.iloc[idx]["time"]
        
        # Predict
        X_current = X_full.iloc[idx:idx+1]
        profit_pred = model.predict_profit(X_current)
        
        # Get actual future price
        future_idx = min(idx + horizon, len(df) - 1)
        future_price = df.iloc[future_idx]["close"]
        
        # Calculate actual profits
        actual_profit_buy = (future_price - current_price) / current_price - 0.001
        actual_profit_sell = (current_price - future_price) / current_price - 0.001
        actual_profit_hold = 0.0
        
        predictions.append({
            "time": current_time,
            "price": current_price,
            "pred_buy": profit_pred.iloc[0]["profit_buy"],
            "pred_sell": profit_pred.iloc[0]["profit_sell"],
            "pred_hold": profit_pred.iloc[0]["profit_hold"],
            "actual_buy": actual_profit_buy,
            "actual_sell": actual_profit_sell,
            "actual_hold": actual_profit_hold
        })
        
        actuals.append({
            "pred_buy": profit_pred.iloc[0]["profit_buy"],
            "actual_buy": actual_profit_buy,
            "pred_sell": profit_pred.iloc[0]["profit_sell"],
            "actual_sell": actual_profit_sell
        })
    
    pred_df = pd.DataFrame(predictions)
    actual_df = pd.DataFrame(actuals)
    
    # Analysis
    print("=" * 80)
    print("PREDICTION ACCURACY ANALYSIS")
    print("=" * 80)
    
    # Correlation
    buy_corr = np.corrcoef(pred_df["pred_buy"], pred_df["actual_buy"])[0, 1]
    sell_corr = np.corrcoef(pred_df["pred_sell"], pred_df["actual_sell"])[0, 1]
    
    print(f"\nCorrelation between predicted and actual profit:")
    print(f"  Buy:  {buy_corr:.4f}")
    print(f"  Sell: {sell_corr:.4f}")
    
    # MAE
    buy_mae = np.mean(np.abs(pred_df["pred_buy"] - pred_df["actual_buy"]))
    sell_mae = np.mean(np.abs(pred_df["pred_sell"] - pred_df["actual_sell"]))
    
    print(f"\nMean Absolute Error:")
    print(f"  Buy:  {buy_mae:.4f}")
    print(f"  Sell: {sell_mae:.4f}")
    
    # Best action accuracy
    pred_df["pred_best"] = pred_df[["pred_buy", "pred_sell", "pred_hold"]].idxmax(axis=1).str.replace("pred_", "")
    pred_df["actual_best"] = pred_df[["actual_buy", "actual_sell", "actual_hold"]].idxmax(axis=1).str.replace("actual_", "")
    
    action_accuracy = (pred_df["pred_best"] == pred_df["actual_best"]).mean()
    print(f"\nBest Action Accuracy: {action_accuracy:.2%}")
    
    # Profit if following predictions
    total_profit = 0
    for _, row in pred_df.iterrows():
        if row["pred_best"] == "buy" and row["pred_buy"] > 0.001:
            total_profit += row["actual_buy"]
        elif row["pred_best"] == "sell" and row["pred_sell"] > 0.001:
            total_profit += row["actual_sell"]
    
    print(f"\nTotal Profit if following predictions: {total_profit:.4f} ({total_profit*100:.2f}%)")
    
    # Buy & Hold comparison
    first_price = pred_df.iloc[0]["price"]
    last_price = pred_df.iloc[-1]["price"]
    buy_hold_profit = (last_price - first_price) / first_price
    print(f"Buy & Hold profit: {buy_hold_profit:.4f} ({buy_hold_profit*100:.2f}%)")
    
    # Distribution of predictions
    print(f"\nPrediction Statistics:")
    print(f"  Buy predictions:  mean={pred_df['pred_buy'].mean():.4f}, std={pred_df['pred_buy'].std():.4f}")
    print(f"  Sell predictions: mean={pred_df['pred_sell'].mean():.4f}, std={pred_df['pred_sell'].std():.4f}")
    print(f"  Hold predictions: mean={pred_df['pred_hold'].mean():.4f}, std={pred_df['pred_hold'].std():.4f}")
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Predicted vs Actual Buy
    axes[0, 0].scatter(pred_df["pred_buy"], pred_df["actual_buy"], alpha=0.5)
    axes[0, 0].plot([pred_df["pred_buy"].min(), pred_df["pred_buy"].max()], 
                    [pred_df["pred_buy"].min(), pred_df["pred_buy"].max()], 'r--')
    axes[0, 0].set_xlabel("Predicted Profit (Buy)")
    axes[0, 0].set_ylabel("Actual Profit (Buy)")
    axes[0, 0].set_title(f"Buy Predictions (corr={buy_corr:.3f})")
    axes[0, 0].grid(True, alpha=0.3)
    
    # Predicted vs Actual Sell
    axes[0, 1].scatter(pred_df["pred_sell"], pred_df["actual_sell"], alpha=0.5)
    axes[0, 1].plot([pred_df["pred_sell"].min(), pred_df["pred_sell"].max()], 
                    [pred_df["pred_sell"].min(), pred_df["pred_sell"].max()], 'r--')
    axes[0, 1].set_xlabel("Predicted Profit (Sell)")
    axes[0, 1].set_ylabel("Actual Profit (Sell)")
    axes[0, 1].set_title(f"Sell Predictions (corr={sell_corr:.3f})")
    axes[0, 1].grid(True, alpha=0.3)
    
    # Prediction distribution
    axes[1, 0].hist(pred_df["pred_buy"], bins=30, alpha=0.5, label="Buy")
    axes[1, 0].hist(pred_df["pred_sell"], bins=30, alpha=0.5, label="Sell")
    axes[1, 0].set_xlabel("Predicted Profit")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].set_title("Prediction Distribution")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Best action over time
    pred_df["datetime"] = pd.to_datetime(pred_df["time"], unit="s")
    action_map = {"buy": 1, "sell": -1, "hold": 0}
    pred_df["pred_action_num"] = pred_df["pred_best"].map(action_map)
    pred_df["actual_action_num"] = pred_df["actual_best"].map(action_map)
    
    axes[1, 1].plot(pred_df["datetime"], pred_df["pred_action_num"], label="Predicted", alpha=0.7)
    axes[1, 1].plot(pred_df["datetime"], pred_df["actual_action_num"], label="Actual", alpha=0.7)
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].set_ylabel("Action (1=Buy, -1=Sell, 0=Hold)")
    axes[1, 1].set_title("Best Action Over Time")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig("data/prediction_analysis.png", dpi=300, bbox_inches="tight")
    print(f"\nAnalysis plot saved to data/prediction_analysis.png")
    plt.close()
    
    return pred_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze model predictions")
    parser.add_argument("--cutoff-time", type=str, required=True)
    parser.add_argument("--model-type", type=str, default="xgboost")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--sample-size", type=int, default=100)
    
    args = parser.parse_args()
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    
    analyze_predictions(
        cutoff_time=cutoff_timestamp,
        model_type=args.model_type,
        horizon=args.horizon,
        sample_size=args.sample_size
    )
