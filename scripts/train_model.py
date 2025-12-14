"""Script to train model on data up to cutoff date."""

import sys
import argparse
from pathlib import Path
from typing import Optional
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering import get_feature_columns
from app.feature_engineering_v2 import prepare_features_v2
from app.models.xgboost_model import XGBoostProfitModel
from app.models.lightgbm_model import LightGBMProfitModel
from app.models.catboost_model import CatBoostProfitModel
from app.models.random_forest_model import RandomForestProfitModel
from app.models.direction_model import DirectionModel
from app.models.ensemble_model import EnsembleModel
from app.utils import parse_date_to_timestamp, format_timestamp

# LSTM import is optional (requires TensorFlow)
try:
    from app.models.lstm_model import LSTMModel
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False
    LSTMModel = None
from app.training.incremental_trainer import IncrementalTrainer


def train_model(
    cutoff_time: int,
    model_type: str = "xgboost",
    target_type: str = "profit",
    horizon: int = 24,
    save_path: Optional[str] = None
):
    """Train model on data up to cutoff time."""
    # Initialize database
    init_database()
    
    # Load data up to cutoff
    print(f"Loading data up to cutoff time: {cutoff_time}")
    df = get_data(end_time=cutoff_time)
    
    if len(df) == 0:
        raise ValueError("No data found up to cutoff time")
    
    print(f"Loaded {len(df)} records")
    
    # Prepare features with improved engineering
    print("Preparing features...")
    df = prepare_features_v2(
        df, 
        include_targets=True, 
        target_type=target_type,
        horizon=horizon
    )
    
    # Get feature columns
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    profit_targets = df[["profit_buy", "profit_sell", "profit_hold"]]
    
    print(f"Features: {len(feature_cols)}")
    print(f"Training samples: {len(X)}")
    print(f"Target type: {target_type}")
    
    # Create model based on type and target
    if target_type == "direction":
        if model_type == "xgboost":
            model = DirectionModel(n_estimators=100, max_depth=6)
        else:
            raise ValueError(f"Direction target only supports xgboost model type, got {model_type}")
    elif model_type == "xgboost":
        model = XGBoostProfitModel(n_estimators=100, max_depth=6)
    elif model_type == "lightgbm":
        model = LightGBMProfitModel(n_estimators=100, max_depth=6)
    elif model_type == "catboost":
        model = CatBoostProfitModel(n_estimators=100, max_depth=6)
    elif model_type == "random_forest":
        model = RandomForestProfitModel(n_estimators=100, max_depth=10)
    elif model_type == "lstm":
        if not LSTM_AVAILABLE:
            raise ValueError("LSTM model requires TensorFlow. Install with: pip install tensorflow")
        model = LSTMModel(sequence_length=24, epochs=20)
    elif model_type == "ensemble":
        # Create diverse ensemble
        models_list = [
            XGBoostProfitModel(n_estimators=100, max_depth=6),
            LightGBMProfitModel(n_estimators=100, max_depth=6),
            CatBoostProfitModel(n_estimators=100, max_depth=6),
            RandomForestProfitModel(n_estimators=100, max_depth=10)
        ]
        if LSTM_AVAILABLE:
            try:
                models_list.append(LSTMModel(sequence_length=24, epochs=20))
            except ImportError as e:
                print(f"⚠️  Skipping LSTM in ensemble: {e}")
        model = EnsembleModel(
            models=models_list,
            method="weighted",
            use_diversity_selection=True
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train model
    print(f"Training {model_type} model with {target_type} target...")
    model.train(X, profit_targets=profit_targets, validation_split=0.2)
    
    # Save model
    if save_path:
        print(f"Saving model to {save_path}")
        model.save(save_path)
    
    # Feature importance
    importance = model.get_feature_importance()
    if importance:
        print("\nTop 10 features:")
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        for feature, score in sorted_features[:10]:
            print(f"  {feature}: {score:.4f}")
    
    print("Training completed!")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train trading model")
    parser.add_argument("--cutoff-time", type=str, required=True, 
                       help="Cutoff date (supports: YYYY-MM-DD, timestamp, or various date formats)")
    parser.add_argument("--model-type", type=str, default="xgboost", 
                       choices=["xgboost", "lightgbm", "catboost", "random_forest", "lstm", "ensemble", "direction"])
    parser.add_argument("--target-type", type=str, default="profit", choices=["profit", "direction"],
                       help="Target type: profit (regression) or direction (classification)")
    parser.add_argument("--horizon", type=int, default=24, help="Prediction horizon")
    parser.add_argument("--save-path", type=str, help="Path to save model")
    
    args = parser.parse_args()
    
    # Parse cutoff time
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    print(f"Parsed cutoff date: {args.cutoff_time} -> {format_timestamp(cutoff_timestamp)}")
    
    train_model(
        cutoff_time=cutoff_timestamp,
        model_type=args.model_type,
        target_type=args.target_type,
        horizon=args.horizon,
        save_path=args.save_path
    )
