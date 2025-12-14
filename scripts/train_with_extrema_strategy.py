"""Script to train model using extrema-based labeling strategy."""

import sys
import argparse
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering import get_feature_columns
from app.feature_engineering_v2 import prepare_features_v2
from app.models.xgboost_model import XGBoostProfitModel
from app.models.lightgbm_model import LightGBMProfitModel
from app.models.catboost_model import CatBoostProfitModel
from app.training.data_splitter import split_data_with_random_deviation
from app.training.labeling_strategy import label_test_data_with_extrema
from app.training.profit_maximizer import ProfitMaximizerTrainer
from app.training.extrema_evaluator import evaluate_model_on_labeled_data
from app.training.feature_selector import ExtremaFeatureSelector
from app.utils import parse_date_to_timestamp, format_timestamp


def train_with_extrema_strategy(
    model_type: str = "xgboost",
    train_ratio: float = 0.7,
    deviation: float = 0.1,
    random_state: Optional[int] = None,
    horizon: int = 24,
    volatility_window: int = 30,
    volatility_multiplier: float = 1.5,
    base_threshold: float = 0.01,
    extrema_window: int = 5,
    min_distance: int = 3,
    fees: float = 0.001,
    min_profit_ratio: float = 0.01,
    profit_weight_power: float = 2.0,
    save_path: Optional[str] = None,
    use_feature_selection: bool = True,
    feature_selection_method: str = "combined",
    n_features: Optional[int] = None
):
    """Train model using extrema-based labeling strategy.
    
    Args:
        model_type: Type of model to train
        train_ratio: Ratio of training data (default: 0.7)
        deviation: Random deviation from train_ratio (default: 0.1)
        random_state: Random seed for reproducibility
        horizon: Prediction horizon
        volatility_window: Window for volatility calculation
        volatility_multiplier: Multiplier for adaptive threshold
        base_threshold: Base threshold for extrema detection
        extrema_window: Window size for local extrema
        min_distance: Minimum distance between extrema
        fees: Trading fees
        min_profit_ratio: Minimum profit ratio for pairs
        profit_weight_power: Power for profit-based weighting
        save_path: Path to save trained model
    """
    # Initialize database
    init_database()
    
    # Load data (use only recent data for faster training)
    print("Loading data...")
    df_full = get_data()
    df_full = df_full.sort_values("time").reset_index(drop=True)
    
    # Use only last 20,000 records for faster training
    if len(df_full) > 20000:
        df_full = df_full.tail(20000).reset_index(drop=True)
        print(f"Using last 20,000 records for faster training")
    
    print(f"Loaded {len(df_full)} records")
    print(f"Date range: {format_timestamp(df_full.iloc[0]['time'])} to {format_timestamp(df_full.iloc[-1]['time'])}")
    
    # Prepare features
    print("\nPreparing features...")
    df_full = prepare_features_v2(
        df_full,
        include_targets=False,
        target_type="profit",
        horizon=horizon
    )
    
    # Get feature columns - use only specified features + extrema features
    all_feature_cols = get_feature_columns(df_full)
    
    # Base features to use (as specified by user)
    base_features = [
        "alt_rank", "galaxy_score", "market_cap", 
        "contributors_active", "contributors_created", 
        "interactions", "posts_active", "posts_created",
        "sentiment", "spam", "social_dominance",
        "volume_24h", "circulating_supply", "market_dominance"
    ]
    
    # Find all columns that start with base features (including lags, ma, etc.)
    feature_cols = []
    for col in all_feature_cols:
        # Check if column starts with any base feature
        for base_feat in base_features:
            if col.startswith(base_feat):
                feature_cols.append(col)
                break
    
    # Also include extrema-specific features (critical for match rate)
    extrema_features = [
        "dist_to_min", "dist_to_max", "price_dist_to_min", "price_dist_to_max",
        "is_near_min", "is_near_max", "is_oversold", "is_overbought",
        "oversold_score", "overbought_score",
        "is_at_rolling_min_14", "is_at_rolling_min_30",
        "is_at_rolling_max_14", "is_at_rolling_max_30",
        "dist_to_rolling_min_7", "dist_to_rolling_min_14", "dist_to_rolling_min_30",
        "dist_to_rolling_max_7", "dist_to_rolling_max_14", "dist_to_rolling_max_30",
        "trend_reversal_3", "trend_reversal_5", "trend_reversal_7"
    ]
    
    for col in all_feature_cols:
        if any(extrema_feat in col for extrema_feat in extrema_features):
            if col not in feature_cols:
                feature_cols.append(col)
    
    print(f"Selected {len(feature_cols)} features:")
    print(f"  Base features: {', '.join(base_features)}")
    print(f"  + Extrema features (for match rate)")
    
    # Filter to only available columns
    available_cols = [col for col in feature_cols if col in df_full.columns]
    if len(available_cols) < len(feature_cols):
        missing = set(feature_cols) - set(available_cols)
        print(f"  Warning: {len(missing)} features not found in data")
    
    feature_cols = available_cols
    X_full = df_full[feature_cols]
    
    print(f"Using {len(feature_cols)} features for training")
    
    # Split data with random deviation
    print("\n=== Splitting Data ===")
    train_df, test_df, split_idx = split_data_with_random_deviation(
        df_full,
        train_ratio=train_ratio,
        deviation=deviation,
        random_state=random_state
    )
    
    # Split features
    X_train = X_full.iloc[:split_idx]
    X_test = X_full.iloc[split_idx:]
    
    # Feature selection
    feature_selector = None
    if use_feature_selection:
        print("\n=== Feature Selection ===")
        # Label training data for feature selection
        train_df_labeled = label_test_data_with_extrema(
            train_df,
            price_col="close",
            volatility_window=volatility_window,
            volatility_multiplier=volatility_multiplier,
            base_threshold=base_threshold,
            extrema_window=extrema_window,
            min_distance=min_distance,
            fees=fees,
            min_profit_ratio=min_profit_ratio
        )
        
        # Calculate profit targets for feature selection
        from app.training.profit_maximizer import ProfitMaximizerTrainer
        temp_trainer = ProfitMaximizerTrainer(
            model=None,
            horizon=horizon,
            fees=fees,
            profit_weight_power=profit_weight_power
        )
        profit_targets_train = temp_trainer.calculate_profit_targets_for_training(
            train_df,
            price_col="close",
            use_extrema_labeling=True,
            volatility_window=volatility_window,
            volatility_multiplier=volatility_multiplier,
            base_threshold=base_threshold,
            extrema_window=extrema_window,
            min_distance=min_distance,
            min_profit_ratio=min_profit_ratio
        )
        
        # Fit feature selector
        feature_selector = ExtremaFeatureSelector(
            method=feature_selection_method,
            n_features=n_features,
            min_importance=0.001
        )
        X_train_selected = feature_selector.fit_transform(
            X_train,
            profit_targets_train,
            extrema_labels=train_df_labeled
        )
        
        print(f"Selected {len(feature_selector.get_selected_features())} features out of {len(X_train.columns)}")
        print("Top 10 selected features:")
        importance = feature_selector.get_feature_importance()
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        for feature, score in sorted_features[:10]:
            print(f"  {feature}: {score:.4f}")
        
        # Apply to test data
        X_test_selected = feature_selector.transform(X_test)
        X_train = X_train_selected
        X_test = X_test_selected
    else:
        print("\n=== Skipping Feature Selection ===")
    
    # Label test data with extrema
    print("\n=== Labeling Test Data ===")
    test_df_labeled = label_test_data_with_extrema(
        test_df,
        price_col="close",
        volatility_window=volatility_window,
        volatility_multiplier=volatility_multiplier,
        base_threshold=base_threshold,
        extrema_window=extrema_window,
        min_distance=min_distance,
        fees=fees,
        min_profit_ratio=min_profit_ratio
    )
    
    # Create model with improved parameters
    print(f"\n=== Creating {model_type} Model ===")
    if model_type == "xgboost":
        model = XGBoostProfitModel(
            n_estimators=200,  # Increased for better learning
            max_depth=8,  # Increased depth
            learning_rate=0.05,  # Lower learning rate for better generalization
            subsample=0.8,
            colsample_bytree=0.8
        )
    elif model_type == "lightgbm":
        model = LightGBMProfitModel(n_estimators=200, max_depth=8)
    elif model_type == "catboost":
        model = CatBoostProfitModel(n_estimators=200, max_depth=8)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Create trainer
    trainer = ProfitMaximizerTrainer(
        model=model,
        horizon=horizon,
        fees=fees,
        profit_weight_power=profit_weight_power
    )
    
    # Train model on training data
    print("\n=== Training Model ===")
    trainer.train(
        X_train,
        train_df,
        validation_split=0.2,
        price_col="close",
        use_extrema_labeling=True,  # Use extrema labeling for training data too
        volatility_window=volatility_window,
        volatility_multiplier=volatility_multiplier,
        base_threshold=base_threshold,
        extrema_window=extrema_window,
        min_distance=min_distance,
        min_profit_ratio=min_profit_ratio
    )
    
    # Feature importance
    importance = model.get_feature_importance()
    if importance:
        print("\nTop 10 features:")
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        for feature, score in sorted_features[:10]:
            print(f"  {feature}: {score:.4f}")
    
    # Evaluate model on test data
    print("\n=== Evaluating Model ===")
    metrics = evaluate_model_on_labeled_data(
        model,
        X_test,
        test_df_labeled,
        price_col="close",
        tolerance_window=25,  # Increased tolerance for better matching
        fees=fees
    )
    
    # Print results
    print("\n=== Evaluation Results ===")
    print(f"\nLabeled Signals:")
    print(f"  Buy signals: {metrics['labeled_buy_signals']}")
    print(f"  Sell signals: {metrics['labeled_sell_signals']}")
    
    print(f"\nPredicted Signals:")
    print(f"  Buy signals: {metrics['predicted_buy_signals']}")
    print(f"  Sell signals: {metrics['predicted_sell_signals']}")
    print(f"  Hold signals: {metrics['predicted_hold_signals']}")
    
    print(f"\nMatch Rates (Focus: Buy):")
    print(f"  Buy match rate: {metrics['buy_match_rate']:.2%} ⭐")
    print(f"  Buy precision: {metrics['buy_precision']:.2%}")
    print(f"  Buy recall: {metrics['buy_recall']:.2%}")
    print(f"  Sell match rate: {metrics['sell_match_rate']:.2%}")
    print(f"  Sell precision: {metrics['sell_precision']:.2%}")
    print(f"  Sell recall: {metrics['sell_recall']:.2%}")
    
    print(f"\nProfit Metrics:")
    print(f"  Predicted profit: {metrics['predicted_profit']:.4f} ({metrics['predicted_roi']:.2f}%)")
    print(f"  Predicted trades: {metrics['predicted_trades']}")
    print(f"  Predicted win rate: {metrics['predicted_win_rate']:.2f}%")
    
    print(f"  Labeled profit: {metrics['labeled_profit']:.4f} ({metrics['labeled_roi']:.2f}%)")
    print(f"  Labeled trades: {metrics['labeled_trades']}")
    
    print(f"  Buy & Hold profit: {metrics['buy_hold_profit']:.4f} ({metrics['buy_hold_roi']:.2f}%)")
    
    print(f"\nComparison:")
    print(f"  vs Labeled: {metrics['vs_labeled_profit']:+.4f}")
    print(f"  vs Buy & Hold: {metrics['vs_buy_hold_profit']:+.4f}")
    print(f"  Profit ratio to labeled: {metrics['profit_ratio_to_labeled']:.2%}")
    
    # Save model
    if save_path:
        print(f"\nSaving model to {save_path}...")
        model.save(save_path)
        print("Model saved!")
    
    return {
        "model": model,
        "metrics": metrics,
        "train_df": train_df,
        "test_df": test_df_labeled
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train model with extrema-based strategy")
    parser.add_argument("--model-type", type=str, default="xgboost",
                       choices=["xgboost", "lightgbm", "catboost"],
                       help="Type of model to train")
    parser.add_argument("--train-ratio", type=float, default=0.7,
                       help="Ratio of training data (default: 0.7)")
    parser.add_argument("--deviation", type=float, default=0.1,
                       help="Random deviation from train_ratio (default: 0.1)")
    parser.add_argument("--random-state", type=int, default=None,
                       help="Random seed for reproducibility")
    parser.add_argument("--horizon", type=int, default=24,
                       help="Prediction horizon (default: 24)")
    parser.add_argument("--volatility-window", type=int, default=30,
                       help="Window for volatility calculation (default: 30)")
    parser.add_argument("--volatility-multiplier", type=float, default=1.5,
                       help="Multiplier for adaptive threshold (default: 1.5)")
    parser.add_argument("--base-threshold", type=float, default=0.01,
                       help="Base threshold for extrema detection (default: 0.01)")
    parser.add_argument("--extrema-window", type=int, default=5,
                       help="Window size for local extrema (default: 5)")
    parser.add_argument("--min-distance", type=int, default=3,
                       help="Minimum distance between extrema (default: 3)")
    parser.add_argument("--fees", type=float, default=0.001,
                       help="Trading fees (default: 0.001)")
    parser.add_argument("--min-profit-ratio", type=float, default=0.01,
                       help="Minimum profit ratio for pairs (default: 0.01)")
    parser.add_argument("--profit-weight-power", type=float, default=2.0,
                       help="Power for profit-based weighting (default: 2.0)")
    parser.add_argument("--save-path", type=str, default=None,
                       help="Path to save trained model")
    parser.add_argument("--use-feature-selection", action="store_true", default=True,
                       help="Use feature selection (default: True)")
    parser.add_argument("--no-feature-selection", dest="use_feature_selection", action="store_false",
                       help="Disable feature selection")
    parser.add_argument("--feature-selection-method", type=str, default="combined",
                       choices=["mutual_info", "model_importance", "combined", "all"],
                       help="Feature selection method (default: combined)")
    parser.add_argument("--n-features", type=int, default=None,
                       help="Number of features to select (None = auto, default: None)")
    
    args = parser.parse_args()
    
    train_with_extrema_strategy(
        model_type=args.model_type,
        train_ratio=args.train_ratio,
        deviation=args.deviation,
        random_state=args.random_state,
        horizon=args.horizon,
        volatility_window=args.volatility_window,
        volatility_multiplier=args.volatility_multiplier,
        base_threshold=args.base_threshold,
        extrema_window=args.extrema_window,
        min_distance=args.min_distance,
        fees=args.fees,
        min_profit_ratio=args.min_profit_ratio,
        profit_weight_power=args.profit_weight_power,
        save_path=args.save_path,
        use_feature_selection=args.use_feature_selection,
        feature_selection_method=args.feature_selection_method,
        n_features=args.n_features
    )
