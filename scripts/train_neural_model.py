"""Script to train neural network model for direction prediction."""

import sys
import argparse
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering import get_feature_columns
from app.feature_engineering_v2 import prepare_features_v2
from app.models.neural_direction_model import NeuralDirectionModel
from app.training.neural_labeling import (
    label_with_guaranteed_profit,
    calculate_label_statistics
)
from app.utils import parse_date_to_timestamp, format_timestamp
import json


def train_neural_model(
    cutoff_time: int,
    sequence_length: int = 24,
    hidden_dim: int = 128,
    num_layers: int = 2,
    n_heads: int = 8,
    dropout: float = 0.2,
    learning_rate: float = 1e-4,
    batch_size: int = 32,
    epochs: int = 50,
    horizon: int = 24,
    min_profit_threshold: float = 0.015,
    validation_split: float = 0.2,
    save_path: Optional[str] = None,
    device: Optional[str] = None
):
    """Train neural network model on data up to cutoff time.
    
    Args:
        cutoff_time: Cutoff timestamp for training data
        sequence_length: Length of input sequences
        hidden_dim: Hidden dimension for LSTM and attention
        num_layers: Number of LSTM layers
        n_heads: Number of attention heads
        dropout: Dropout rate
        learning_rate: Learning rate for optimizer
        batch_size: Batch size for training
        epochs: Number of training epochs
        horizon: Prediction horizon
        min_profit_threshold: Minimum profit threshold for labeling
        validation_split: Fraction of data for validation
        save_path: Path to save model
        device: Device to use ('cuda' or 'cpu')
    """
    # Initialize database
    init_database()
    
    # Load data up to cutoff
    print(f"Loading data up to cutoff time: {format_timestamp(cutoff_time)}")
    df = get_data(end_time=cutoff_time)
    
    if len(df) == 0:
        raise ValueError("No data found up to cutoff time")
    
    print(f"Loaded {len(df)} records")
    
    # Sort by time
    df = df.sort_values("time").reset_index(drop=True)
    
    # Prepare features
    print("Preparing features...")
    df = prepare_features_v2(
        df,
        include_targets=False,
        target_type="direction",
        horizon=horizon
    )
    
    # Get feature columns
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].copy()
    
    print(f"Features: {len(feature_cols)}")
    print(f"Training samples: {len(X)}")
    
    # Label data with guaranteed profit
    print(f"Labeling data with min_profit_threshold={min_profit_threshold}...")
    labeled_df = label_with_guaranteed_profit(
        df,
        price_col="close",
        horizon=horizon,
        min_profit_threshold=min_profit_threshold,
        fees=0.001
    )
    
    # Print label statistics
    stats = calculate_label_statistics(labeled_df)
    print("\nLabel Statistics:")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Buy: {stats['buy_count']} ({stats['buy_ratio']:.2%})")
    print(f"  Sell: {stats['sell_count']} ({stats['sell_ratio']:.2%})")
    print(f"  Hold: {stats['hold_count']} ({stats['hold_ratio']:.2%})")
    
    if 'avg_buy_profit' in stats:
        print(f"  Average buy profit: {stats['avg_buy_profit']:.4f}")
    if 'avg_sell_profit' in stats:
        print(f"  Average sell profit: {stats['avg_sell_profit']:.4f}")
    
    # Create direction labels
    direction_labels = labeled_df["direction"].values
    direction_df = pd.DataFrame({"direction": direction_labels})
    
    # Create profit targets for compatibility (not used for neural model, but needed for interface)
    profit_targets = pd.DataFrame({
        "profit_buy": labeled_df.get("expected_profit_buy", 0.0),
        "profit_sell": labeled_df.get("expected_profit_sell", 0.0),
        "profit_hold": np.zeros(len(labeled_df))
    })
    
    # Filter out rows where we don't have enough history for sequences
    # We need at least sequence_length samples before we can create sequences
    min_samples = sequence_length + 1
    if len(X) < min_samples:
        raise ValueError(f"Need at least {min_samples} samples, got {len(X)}")
    
    # Remove last 'horizon' rows (they don't have future labels)
    X_train = X.iloc[:-horizon].copy()
    direction_train = direction_df.iloc[:-horizon].copy()
    profit_targets_train = profit_targets.iloc[:-horizon].copy()
    
    print(f"\nAfter filtering for sequence requirements:")
    print(f"  Training samples: {len(X_train)}")
    
    # Create model
    print(f"\nCreating neural network model...")
    print(f"  Sequence length: {sequence_length}")
    print(f"  Hidden dimension: {hidden_dim}")
    print(f"  LSTM layers: {num_layers}")
    print(f"  Attention heads: {n_heads}")
    print(f"  Dropout: {dropout}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {epochs}")
    
    model = NeuralDirectionModel(
        sequence_length=sequence_length,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        n_heads=n_heads,
        dropout=dropout,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        device=device
    )
    
    # Train model
    print("\nTraining model...")
    model.train(
        X_train,
        y=direction_train,
        profit_targets=profit_targets_train,
        validation_split=validation_split
    )
    
    # Print training history
    if model.train_history:
        print("\nTraining History:")
        print(f"  Final train loss: {model.train_history['train_loss'][-1]:.4f}")
        print(f"  Final val loss: {model.train_history['val_loss'][-1]:.4f}")
        print(f"  Final train accuracy: {model.train_history['train_acc'][-1]:.4f}")
        print(f"  Final val accuracy: {model.train_history['val_acc'][-1]:.4f}")
    
    # Save model
    if save_path:
        print(f"\nSaving model to {save_path}")
        model.save(save_path)
        
        # Save training metadata
        metadata = {
            "cutoff_time": cutoff_time,
            "cutoff_time_formatted": format_timestamp(cutoff_time),
            "n_samples": len(X_train),
            "n_features": len(feature_cols),
            "sequence_length": sequence_length,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "n_heads": n_heads,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": epochs,
            "horizon": horizon,
            "min_profit_threshold": min_profit_threshold,
            "label_statistics": stats,
            "train_history": {
                "final_train_loss": model.train_history["train_loss"][-1] if model.train_history["train_loss"] else None,
                "final_val_loss": model.train_history["val_loss"][-1] if model.train_history["val_loss"] else None,
                "final_train_acc": model.train_history["train_acc"][-1] if model.train_history["train_acc"] else None,
                "final_val_acc": model.train_history["val_acc"][-1] if model.train_history["val_acc"] else None,
            }
        }
        
        metadata_path = str(save_path).replace(".pkl", "_metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        print(f"Saved metadata to {metadata_path}")
    
    print("\nTraining completed!")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train neural network model")
    parser.add_argument(
        "--cutoff-time",
        type=str,
        required=True,
        help="Cutoff date (supports: YYYY-MM-DD, timestamp, or various date formats)"
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=24,
        help="Sequence length for LSTM input"
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension for LSTM and attention"
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=2,
        help="Number of LSTM layers"
    )
    parser.add_argument(
        "--n-heads",
        type=int,
        default=8,
        help="Number of attention heads"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout rate"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of epochs"
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=24,
        help="Prediction horizon"
    )
    parser.add_argument(
        "--min-profit-threshold",
        type=float,
        default=0.015,
        help="Minimum profit threshold for labeling (e.g., 0.015 = 1.5%%)"
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.2,
        help="Validation split ratio"
    )
    parser.add_argument(
        "--save-path",
        type=str,
        help="Path to save model"
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        help="Device to use (cpu or cuda)"
    )
    
    args = parser.parse_args()
    
    # Parse cutoff time
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    print(f"Parsed cutoff date: {args.cutoff_time} -> {format_timestamp(cutoff_timestamp)}")
    
    # Default save path
    if not args.save_path:
        args.save_path = f"models/neural_direction_model_{cutoff_timestamp}.pkl"
    
    # Create models directory if needed
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    
    train_neural_model(
        cutoff_time=cutoff_timestamp,
        sequence_length=args.sequence_length,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        horizon=args.horizon,
        min_profit_threshold=args.min_profit_threshold,
        validation_split=args.validation_split,
        save_path=args.save_path,
        device=args.device
    )
