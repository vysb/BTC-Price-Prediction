"""Test data quality before training."""

# CRITICAL: Configure TensorFlow BEFORE any imports to avoid MPS/GPU hanging issues
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU usage

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data
from app.features import prepare_features, prepare_sequences
from app.trainer import split_data
from app.models import create_price_prediction_model

df = get_data(limit=500)
df_features = prepare_features(df)

lookback = 10
forecast_horizons = [1, 24, 168]

X, y_price, y_trend = prepare_sequences(
    df_features,
    target_col='close',
    lookback=lookback,
    forecast_horizons=forecast_horizons
)

X_train, X_val, _, y_price_train, y_price_val, _ = split_data(
    X, y_price, test_size=0.15, val_size=0.15
)

print("Data quality check:")
print(f"X_train: shape={X_train.shape}, dtype={X_train.dtype}")
print(f"  NaN: {np.isnan(X_train).any()}, Inf: {np.isinf(X_train).any()}")
print(f"  Min: {np.nanmin(X_train)}, Max: {np.nanmax(X_train)}")
print(f"y_price_train: shape={y_price_train.shape}, dtype={y_price_train.dtype}")
print(f"  NaN: {np.isnan(y_price_train).any()}, Inf: {np.isinf(y_price_train).any()}")
print(f"  Min: {np.nanmin(y_price_train)}, Max: {np.nanmax(y_price_train)}")

# Create model
model = create_price_prediction_model(
    input_shape=(X_train.shape[1], X_train.shape[2]),
    forecast_horizons=forecast_horizons,
    lstm_units=[32, 16]
)

# Prepare as list
y_train_list = [y_price_train[:, i] for i in range(len(forecast_horizons))]
y_val_list = [y_price_val[:, i] for i in range(len(forecast_horizons))]

print(f"\nTargets as lists:")
print(f"  Shapes: {[v.shape for v in y_train_list]}")
print(f"  NaN: {[np.isnan(v).any() for v in y_train_list]}")
print(f"  Inf: {[np.isinf(v).any() for v in y_train_list]}")

print(f"\nTesting forward pass...")
test_X = X_train[:1]
test_output = model(test_X, training=False)
print(f"  Output shapes: {[out.shape for out in test_output]}")

print(f"\nTesting single batch training...")
try:
    print("Starting fit() without callbacks...")
    history = model.fit(
        X_train[:16],  # First batch only
        [v[:16] for v in y_train_list],
        validation_data=(X_val[:16], [v[:16] for v in y_val_list]),
        epochs=1,
        batch_size=16,
        callbacks=[],  # No callbacks for testing
        verbose=1
    )
    print("✅ SUCCESS!")
    
    print("\nTesting with callback...")
    from app.trainer import DetailedTrainingLogger
    cb = DetailedTrainingLogger('Test')
    
    history2 = model.fit(
        X_train[:16],  # First batch only
        [v[:16] for v in y_train_list],
        validation_data=(X_val[:16], [v[:16] for v in y_val_list]),
        epochs=1,
        batch_size=16,
        callbacks=[cb],
        verbose=0
    )
    print("✅ SUCCESS with callback!")
except Exception as e:
    print(f"❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
