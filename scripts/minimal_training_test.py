"""Minimal test to verify training logging works."""

import sys
from pathlib import Path
import numpy as np
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data
from app.features import prepare_features, prepare_sequences
from app.models import create_price_prediction_model, create_trend_prediction_model
from app.trainer import split_data, DetailedTrainingLogger
from tensorflow import keras
from tensorflow.keras import callbacks


def main():
    """Minimal training test with full logging."""
    print("=" * 80)
    print("MINIMAL TRAINING TEST - Full Cycle")
    print("=" * 80)
    
    # Load minimal data
    print("\n📥 Loading minimal data (500 records)...")
    df = get_data(limit=500)
    print(f"✅ Loaded {len(df)} records")
    
    # Prepare features
    print("\n🔧 Preparing features...")
    df_features = prepare_features(df)
    print(f"✅ Features: {len(df_features.columns)} columns")
    
    # Prepare sequences with minimal lookback
    print("\n📊 Preparing sequences...")
    lookback = 10  # Very small for fast test
    forecast_horizons = [1, 24, 168]
    
    X, y_price, y_trend = prepare_sequences(
        df_features,
        target_col='close',
        lookback=lookback,
        forecast_horizons=forecast_horizons
    )
    
    print(f"✅ Created {len(X)} sequences")
    print(f"   Input shape: {X.shape}")
    
    # Split data
    print("\n📊 Splitting data...")
    X_train, X_val, X_test, y_price_train, y_price_val, y_price_test = split_data(
        X, y_price, test_size=0.15, val_size=0.15
    )
    _, _, _, y_trend_train, y_trend_val, y_trend_test = split_data(
        X, y_trend, test_size=0.15, val_size=0.15
    )
    
    print(f"✅ Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create small models
    print("\n🏗️  Creating models...")
    input_shape = (X_train.shape[1], X_train.shape[2])
    
    price_model = create_price_prediction_model(
        input_shape=input_shape,
        forecast_horizons=forecast_horizons,
        lstm_units=[32, 16],  # Very small for fast test
        dropout_rate=0.2
    )
    
    trend_model = create_trend_prediction_model(
        input_shape=input_shape,
        forecast_horizons=forecast_horizons,
        lstm_units=[32, 16],  # Very small for fast test
        dropout_rate=0.2
    )
    
    print(f"✅ Models created")
    print(f"   Price model params: {price_model.count_params():,}")
    print(f"   Trend model params: {trend_model.count_params():,}")
    
    # Prepare targets as LISTS (not dicts) - TensorFlow matches by position
    y_price_train_list = [y_price_train[:, i] for i in range(len(forecast_horizons))]
    y_price_val_list = [y_price_val[:, i] for i in range(len(forecast_horizons))]
    y_trend_train_list = [y_trend_train[:, i] for i in range(len(forecast_horizons))]
    y_trend_val_list = [y_trend_val[:, i] for i in range(len(forecast_horizons))]
    
    # Train price model with detailed logging
    print(f"\n{'='*80}")
    print("💰 TRAINING PRICE MODEL")
    print(f"{'='*80}")
    
    callback_list = [
        DetailedTrainingLogger(model_name="Price Prediction Model"),
        callbacks.EarlyStopping(
            monitor='val_loss',  # Use overall val_loss
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    print(f"\n🚀 Starting training...")
    print(f"   Epochs: 2")
    print(f"   Batch size: 16")
    print(f"   Steps per epoch: ~{len(X_train) // 16}")
    print(f"\n{'─'*80}\n")
    
    history = price_model.fit(
        X_train,
        y_price_train_list,  # Use list instead of dict
        validation_data=(X_val, y_price_val_list),  # Use list instead of dict
        epochs=2,
        batch_size=16,
        callbacks=callback_list,
        verbose=0  # Set to 0 so our callback handles all output
    )
    
    print(f"\n✅ Price model training completed!")
    
    # Train trend model
    print(f"\n{'='*80}")
    print("📈 TRAINING TREND MODEL")
    print(f"{'='*80}")
    
    monitor_output = f'trend_{forecast_horizons[0]}h'
    
    callback_list = [
        DetailedTrainingLogger(model_name="Trend Prediction Model"),
        callbacks.EarlyStopping(
            monitor='val_loss',  # Use overall val_loss
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    print(f"\n🚀 Starting training...")
    print(f"   Epochs: 2")
    print(f"   Batch size: 16")
    print(f"   Steps per epoch: ~{len(X_train) // 16}")
    print(f"\n{'─'*80}\n")
    
    history = trend_model.fit(
        X_train,
        y_trend_train_list,  # Use list instead of dict
        validation_data=(X_val, y_trend_val_list),  # Use list instead of dict
        epochs=2,
        batch_size=16,
        callbacks=callback_list,
        verbose=0  # Set to 0 so our callback handles all output
    )
    
    print(f"\n✅ Trend model training completed!")
    
    # Quick prediction test
    print(f"\n{'='*80}")
    print("🔮 TESTING PREDICTIONS")
    print(f"{'='*80}")
    
    print(f"Generating predictions on {len(X_test)} test samples...")
    price_pred = price_model.predict(X_test[:10], verbose=1)
    trend_pred = trend_model.predict(X_test[:10], verbose=1)
    
    print(f"✅ Predictions generated successfully!")
    print(f"   Price predictions shape: {[p.shape for p in price_pred]}")
    print(f"   Trend predictions shape: {[p.shape for p in trend_pred]}")
    
    print(f"\n{'='*80}")
    print("✅ MINIMAL TEST COMPLETED SUCCESSFULLY!")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
