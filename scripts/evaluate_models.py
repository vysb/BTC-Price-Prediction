"""Evaluate trained models with trading strategy (uses existing models, doesn't retrain)."""

import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, get_data_count
from app.predictor import load_models
from app.features import prepare_features, prepare_sequences
from app.trainer import split_data
from app.model_metadata import load_model_metadata, validate_metadata, get_training_data_boundary
from app.evaluator import (
    evaluate_price_predictions,
    evaluate_trend_predictions,
    print_evaluation_results,
    evaluate_trading_strategy,
    print_trading_metrics
)
import numpy as np


def main():
    """Evaluate existing trained models."""
    print("=" * 80)
    print("MODEL EVALUATION (Using Existing Models)")
    print("=" * 80)
    
    # Check database
    data_count = get_data_count()
    print(f"\n📊 Database contains {data_count:,} records")
    
    if data_count < 1000:
        print("❌ Not enough data in database")
        return
    
    # Check for models
    model_dir = Path(__file__).parent.parent / "models"
    
    if not model_dir.exists():
        print(f"❌ Model directory not found: {model_dir}")
        print("\n💡 Please train models first:")
        print("   modal run scripts/train_modal.py")
        return
    
    # Load models
    print(f"\n📥 Loading models from {model_dir}...")
    try:
        price_model, trend_model = load_models(model_dir)
        print("✅ Models loaded successfully")
    except FileNotFoundError as e:
        print(f"❌ Error loading models: {e}")
        print("\n💡 Please train models first:")
        print("   modal run scripts/train_modal.py")
        return
    
    # Load and validate metadata
    print(f"\n📋 Loading model metadata...")
    metadata = load_model_metadata(model_dir)
    
    if not metadata:
        print("❌ Model metadata not found!")
        print("   Models must be trained with metadata support.")
        print("   Please retrain models using train_model.py or train_modal.py")
        return
    
    is_valid, error_msg = validate_metadata(model_dir)
    if not is_valid:
        print(f"❌ Metadata validation failed: {error_msg}")
        return
    
    # Get configuration from metadata
    training_config = metadata.get('training_config', {})
    data_info = metadata.get('data_info', {})
    lookback = training_config.get('lookback', 60)
    forecast_horizons = training_config.get('forecast_horizons', [1, 24, 168])
    test_size = training_config.get('test_size', 0.15)
    val_size = training_config.get('val_size', 0.15)
    
    print(f"✅ Metadata loaded:")
    print(f"   Training platform: {metadata.get('training_platform', 'unknown')}")
    print(f"   Lookback: {lookback}")
    print(f"   Forecast horizons: {forecast_horizons}")
    print(f"   Training ended at record: {data_info.get('last_record_index', 'N/A')}")
    print(f"   Training used {data_info.get('record_count', 'N/A')} records")
    
    # Get training data boundary
    boundary = get_training_data_boundary(model_dir)
    if boundary:
        last_training_idx = boundary.get('last_record_index')
        print(f"\n📊 Training data boundary:")
        print(f"   Last training record index: {last_training_idx}")
        print(f"   Last training timestamp: {boundary.get('last_timestamp')}")
    
    # Load ALL data from database (including training and new data)
    print("\n📥 Loading ALL data from database...")
    df_all = get_data(limit=None)
    print(f"Loaded {len(df_all)} total records")
    
    # IMPORTANT: Use only data UP TO the training boundary for evaluation
    # This ensures we evaluate on the same test set that was used during training
    if boundary and boundary.get('last_record_index') is not None:
        last_training_idx = boundary['last_record_index']
        # Use data up to and including the last training record
        df = df_all.iloc[:last_training_idx + 1].copy()
        print(f"✅ Using data up to training boundary: {len(df)} records (index 0-{last_training_idx})")
    else:
        # Fallback: use all data
        df = df_all
        print(f"⚠️  No boundary info in metadata - using all data")
    
    # Prepare features and sequences
    print("\n🔧 Preparing data for evaluation...")
    df_features = prepare_features(df)
    
    X, y_price, y_trend = prepare_sequences(
        df_features,
        target_col='close',
        lookback=lookback,
        forecast_horizons=forecast_horizons
    )
    
    print(f"✅ Created {len(X)} sequences")
    print(f"📐 Input shape: {X.shape}")
    
    # Split data (same split as training would use - from metadata)
    print("\n📊 Splitting data...")
    print(f"   Using test_size={test_size}, val_size={val_size} from metadata")
    X_train, X_val, X_test, y_price_train, y_price_val, y_price_test = split_data(
        X, y_price, test_size=test_size, val_size=val_size
    )
    _, _, _, y_trend_train, y_trend_val, y_trend_test = split_data(
        X, y_trend, test_size=test_size, val_size=val_size
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Evaluate on test set
    print(f"\n{'='*80}")
    print("📈 MODEL EVALUATION ON TEST SET")
    print(f"{'='*80}")
    print("🔍 Generating predictions on test set...")
    eval_start = time.time()
    
    # Predictions
    print(f"   📊 Running predictions on {len(X_test):,} test samples...")
    price_predictions = price_model.predict(X_test, verbose=0)
    trend_predictions = trend_model.predict(X_test, verbose=0)
    print(f"   ✅ Predictions completed")
    
    # Convert to numpy arrays
    print(f"   🔄 Processing predictions...")
    y_price_pred = np.column_stack([pred.flatten() for pred in price_predictions])
    y_trend_pred = np.column_stack([pred.flatten() for pred in trend_predictions])
    
    # Evaluate
    print(f"   📈 Calculating metrics...")
    price_metrics = evaluate_price_predictions(
        y_price_test, y_price_pred, forecast_horizons
    )
    trend_metrics = evaluate_trend_predictions(
        y_trend_test, y_trend_pred, forecast_horizons
    )
    
    eval_time = time.time() - eval_start
    print(f"   ⏱️  Evaluation time: {eval_time:.2f}s")
    
    # Print results
    print_evaluation_results(price_metrics, trend_metrics, forecast_horizons)
    
    # Evaluate trading strategy
    print(f"\n{'='*80}")
    print("💹 TRADING STRATEGY EVALUATION")
    print(f"{'='*80}")
    
    # Get current prices and timestamps for test set
    # Map test set indices back to original dataframe
    test_indices_start = len(X_train) + len(X_val)
    test_indices_end = test_indices_start + len(X_test)
    
    # Map sequence indices to original df indices
    # Sequences start at index 'lookback' in original df
    max_horizon = max(forecast_horizons)
    test_start_idx_in_df = lookback + test_indices_start
    test_end_idx_in_df = lookback + test_indices_end + max_horizon
    
    # Ensure we don't go beyond df length
    if test_end_idx_in_df > len(df_features):
        test_end_idx_in_df = len(df_features)
    
    if test_start_idx_in_df < len(df_features):
        df_test = df_features.iloc[test_start_idx_in_df:test_end_idx_in_df].copy()
        current_prices_test = df_test['close'].values[:len(X_test)]
        timestamps_test = df_test['time'].values[:len(X_test)] if 'time' in df_test.columns else None
        
        # Evaluate trading for each horizon
        for i, horizon in enumerate(forecast_horizons):
            print(f"\n📊 Trading evaluation for {horizon}h horizon...")
            
            # Get predictions for this horizon
            y_pred_price_h = y_price_pred[:, i]
            y_pred_trend_h = y_trend_pred[:, i]
            y_true_price_h = y_price_test[:, i]
            y_true_trend_h = y_trend_test[:, i]
            
            # Remove NaN values
            mask = ~(np.isnan(y_pred_price_h) | np.isnan(y_true_price_h) | 
                    np.isnan(y_pred_trend_h) | np.isnan(y_true_trend_h))
            
            if mask.sum() > 0:
                current_p = current_prices_test[mask][:mask.sum()]
                future_p = y_true_price_h[mask]
                pred_p = y_pred_price_h[mask]
                pred_t = y_pred_trend_h[mask]  # Already extracted above
                true_t = y_true_trend_h[mask]
                ts = timestamps_test[mask] if timestamps_test is not None else None
                
                # Save log path
                log_dir = model_dir / "trading_logs"
                log_dir.mkdir(exist_ok=True)
                log_path = log_dir / f"trading_log_{horizon}h.csv"
                
                # Evaluate trading strategy
                trading_results = evaluate_trading_strategy(
                    current_prices=current_p,
                    y_true_prices=future_p,
                    y_pred_prices=pred_p,
                    y_true_trends=true_t.astype(int),
                    y_pred_trends=pred_t,
                    timestamps=ts,
                    forecast_horizon=horizon,
                    min_price_change_pct=1.0,
                    min_confidence=0.6,
                    initial_capital=1000.0,
                    fixed_trade_amount=100.0,
                    save_log_path=str(log_path)
                )
                
                # Print trading metrics
                print_trading_metrics(trading_results, forecast_horizon=horizon)
    
    print(f"\n{'='*80}")
    print("✅ Evaluation completed successfully!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
