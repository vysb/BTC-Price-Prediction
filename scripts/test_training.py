"""Quick test of model training with reduced epochs."""

import sys
from pathlib import Path
import time
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, get_data_count
from app.trainer import train_models
from app.evaluator import (
    evaluate_price_predictions,
    evaluate_trend_predictions,
    print_evaluation_results,
    evaluate_trading_strategy,
    print_trading_metrics
)
import numpy as np


def main():
    """Test model training with reduced epochs."""
    print("=" * 80)
    print("QUICK TRAINING TEST")
    print("=" * 80)
    
    # Check database
    data_count = get_data_count()
    print(f"\n📊 Database contains {data_count:,} records")
    
    if data_count < 1000:
        print("❌ Not enough data")
        return
    
    # Load data (limit for faster testing)
    print("\n📥 Loading data from database...")
    # Use last 2000 records for faster testing
    df = get_data(limit=2000)
    print(f"Loaded {len(df)} records (limited for testing)")
    
    # Configuration with reduced parameters for faster testing
    lookback = 30  # Reduced from 60
    forecast_horizons = [1, 24, 168]
    epochs = 3  # Reduced for quick test
    batch_size = 64  # Increased batch size for faster training
    patience = 2
    
    # Model directory
    model_dir = Path(__file__).parent.parent / "models"
    model_dir.mkdir(exist_ok=True)
    
    print(f"\n⚙️  Configuration (TEST MODE):")
    print(f"  Lookback window: {lookback} hours")
    print(f"  Forecast horizons: {forecast_horizons} hours")
    print(f"  Epochs: {epochs} (reduced for testing)")
    print(f"  Batch size: {batch_size}")
    
    # Train models with simplified architecture
    print("\n🚀 Starting model training...")
    try:
        # Import models module to modify architecture
        from app.models import create_price_prediction_model, create_trend_prediction_model
        from app.features import prepare_features, prepare_sequences
        from app.trainer import split_data
        from app.trainer import train_price_model, train_trend_model
        import numpy as np
        
        # Prepare data
        print("\n" + "="*80)
        print("📊 DATA PREPARATION")
        print("="*80)
        print("🔧 Step 1/4: Preparing features...")
        start_time = time.time()
        df_features = prepare_features(df)
        elapsed = time.time() - start_time
        print(f"   ✅ Features prepared: {len(df_features.columns)} columns")
        print(f"   ⏱️  Time: {elapsed:.2f}s")
        
        print(f"\n🔧 Step 2/4: Preparing sequences...")
        start_time = time.time()
        X, y_price, y_trend = prepare_sequences(
            df_features,
            target_col='close',
            lookback=lookback,
            forecast_horizons=forecast_horizons
        )
        elapsed = time.time() - start_time
        print(f"   ✅ Created {len(X)} sequences")
        print(f"   📐 Input shape: {X.shape}")
        print(f"   📐 Price targets shape: {y_price.shape}")
        print(f"   📐 Trend targets shape: {y_trend.shape}")
        print(f"   ⏱️  Time: {elapsed:.2f}s")
        
        print(f"\n🔧 Step 3/4: Splitting data...")
        start_time = time.time()
        X_train, X_val, X_test, y_price_train, y_price_val, y_price_test = split_data(
            X, y_price, test_size=0.15, val_size=0.15
        )
        _, _, _, y_trend_train, y_trend_val, y_trend_test = split_data(
            X, y_trend, test_size=0.15, val_size=0.15
        )
        elapsed = time.time() - start_time
        print(f"   ✅ Data split completed")
        print(f"   📊 Train set: {len(X_train):,} samples ({len(X_train)/len(X)*100:.1f}%)")
        print(f"   📊 Validation set: {len(X_val):,} samples ({len(X_val)/len(X)*100:.1f}%)")
        print(f"   📊 Test set: {len(X_test):,} samples ({len(X_test)/len(X)*100:.1f}%)")
        print(f"   ⏱️  Time: {elapsed:.2f}s")
        
        # Create models with simplified architecture (smaller LSTM)
        print(f"\n🔧 Step 4/4: Creating models...")
        start_time = time.time()
        input_shape = (X_train.shape[1], X_train.shape[2])
        print(f"   📐 Input shape: {input_shape}")
        print(f"   🏗️  Architecture: LSTM [{64}, {32}]")
        print(f"   🎯 Outputs: {len(forecast_horizons)} horizons ({forecast_horizons})")
        
        # Use smaller LSTM units for faster training
        price_model = create_price_prediction_model(
            input_shape=input_shape,
            forecast_horizons=forecast_horizons,
            lstm_units=[64, 32],  # Reduced from [128, 64]
            dropout_rate=0.2
        )
        
        trend_model = create_trend_prediction_model(
            input_shape=input_shape,
            forecast_horizons=forecast_horizons,
            lstm_units=[64, 32],  # Reduced from [128, 64]
            dropout_rate=0.2
        )
        
        total_params_price = price_model.count_params()
        total_params_trend = trend_model.count_params()
        elapsed = time.time() - start_time
        print(f"   ✅ Models created")
        print(f"   📊 Price model parameters: {total_params_price:,}")
        print(f"   📊 Trend model parameters: {total_params_trend:,}")
        print(f"   ⏱️  Time: {elapsed:.2f}s")
        
        print(f"\n{'='*80}")
        print("🚀 MODEL TRAINING")
        print(f"{'='*80}")
        
        # Train price model
        print(f"\n{'─'*80}")
        print("💰 Training Price Prediction Model")
        print(f"{'─'*80}")
        training_start = time.time()
        
        # Test without callbacks first
        print("Testing training without callbacks...")
        input_shape = (X_train.shape[1], X_train.shape[2])
        test_model = create_price_prediction_model(
            input_shape=input_shape,
            forecast_horizons=forecast_horizons,
            lstm_units=[64, 32],
            dropout_rate=0.2
        )
        y_train_list = [y_price_train[:, i] for i in range(len(forecast_horizons))]
        y_val_list = [y_price_val[:, i] for i in range(len(forecast_horizons))]
        
        print("Starting fit() without callbacks...")
        test_history = test_model.fit(
            X_train[:128],  # Small subset
            [v[:128] for v in y_train_list],
            validation_data=(X_val[:64], [v[:64] for v in y_val_list]),
            epochs=1,
            batch_size=batch_size,
            callbacks=[],
            verbose=1
        )
        print("✅ Training works without callbacks!")
        
        price_model, price_history = train_price_model(
            X_train, y_price_train,
            X_val, y_price_val,
            forecast_horizons=forecast_horizons,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            model_dir=model_dir
        )
        
        price_training_time = time.time() - training_start
        print(f"\n✅ Price model training completed in {price_training_time/60:.2f} minutes")
        
        # Train trend model
        print(f"\n{'─'*80}")
        print("📈 Training Trend Prediction Model")
        print(f"{'─'*80}")
        training_start = time.time()
        trend_model, trend_history = train_trend_model(
            X_train, y_trend_train,
            X_val, y_trend_val,
            forecast_horizons=forecast_horizons,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            model_dir=model_dir
        )
        
        trend_training_time = time.time() - training_start
        print(f"\n✅ Trend model training completed in {trend_training_time/60:.2f} minutes")
        
        total_training_time = price_training_time + trend_training_time
        print(f"\n{'='*80}")
        print(f"✅ TOTAL TRAINING TIME: {total_training_time/60:.2f} minutes ({total_training_time:.1f}s)")
        print(f"{'='*80}")
        
        training_info = {
            'price_history': price_history,
            'trend_history': trend_history,
            'test_data': {
                'X_test': X_test,
                'y_price_test': y_price_test,
                'y_trend_test': y_trend_test
            }
        }
        
        # Evaluate on test set
        print(f"\n{'='*80}")
        print("📈 MODEL EVALUATION")
        print(f"{'='*80}")
        print("🔍 Generating predictions on test set...")
        eval_start = time.time()
        test_data = training_info['test_data']
        X_test = test_data['X_test']
        y_price_test = test_data['y_price_test']
        y_trend_test = test_data['y_trend_test']
        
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
        print("\n💹 Evaluating trading strategy...")
        from app.features import prepare_features
        
        # Get current prices and timestamps for test set
        # We need to get the original data to extract current prices
        test_indices_start = len(X_train) + len(X_val)
        test_indices_end = test_indices_start + len(X_test)
        
        # Load original data to get current prices and timestamps
        df_all = get_data()
        df_features_all = prepare_features(df_all)
        
        # Get test period data
        lookback = 30  # Same as in training
        test_start_idx = test_indices_start + lookback
        test_end_idx = test_indices_end + max(forecast_horizons)
        
        if test_end_idx <= len(df_features_all):
            df_test = df_features_all.iloc[test_start_idx:test_end_idx].copy()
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
                    pred_t = y_pred_trend_h[mask]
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
        
        print("\n✅ Test completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
