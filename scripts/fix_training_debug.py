"""Debug and fix training issue."""

import sys
from pathlib import Path
import numpy as np
import traceback

sys.stdout = sys.__stdout__
sys.stderr = sys.__stderr__

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data
from app.features import prepare_features, prepare_sequences
from app.models import create_price_prediction_model
from app.trainer import split_data
from tensorflow import keras
from tensorflow.keras import callbacks
import tensorflow as tf


def main():
    """Debug training with output name check."""
    sys.stdout.write("=" * 80 + "\n")
    sys.stdout.write("TRAINING DEBUG - Output Names Check\n")
    sys.stdout.write("=" * 80 + "\n")
    sys.stdout.flush()
    
    # Load minimal data
    df = get_data(limit=200)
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
    
    # Create model
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = create_price_prediction_model(
        input_shape=input_shape,
        forecast_horizons=forecast_horizons,
        lstm_units=[32, 16],
        dropout_rate=0.2
    )
    
    sys.stdout.write(f"\n🔍 MODEL OUTPUT NAMES:\n")
    for i, output in enumerate(model.outputs):
        sys.stdout.write(f"   Output {i}: {output.name}\n")
    sys.stdout.flush()
    
    sys.stdout.write(f"\n🔍 MODEL OUTPUT NAMES (from model):\n")
    output_names = [out.name for out in model.outputs]
    sys.stdout.write(f"   {output_names}\n")
    sys.stdout.flush()
    
    # Check compiled loss
    sys.stdout.write(f"\n🔍 COMPILED LOSS:\n")
    if hasattr(model, 'compiled_loss'):
        sys.stdout.write(f"   Compiled loss: {model.compiled_loss}\n")
    sys.stdout.flush()
    
    # Prepare targets as LISTS (not dicts) - TensorFlow matches by position
    sys.stdout.write(f"\n🔍 PREPARING TARGETS:\n")
    y_train_list = [y_price_train[:, i] for i in range(len(forecast_horizons))]
    y_val_list = [y_price_val[:, i] for i in range(len(forecast_horizons))]
    sys.stdout.write(f"   Target list shapes: {[v.shape for v in y_train_list]}\n")
    sys.stdout.write(f"   Val list shapes: {[v.shape for v in y_val_list]}\n")
    sys.stdout.flush()
    
    # Check output info
    sys.stdout.write(f"\n🔍 MODEL OUTPUT INFO:\n")
    sys.stdout.write(f"   Output names: {output_names}\n")
    sys.stdout.write(f"   Output layers: {[layer.name for layer in model.layers if 'price' in layer.name]}\n")
    sys.stdout.flush()
    
    # Test training with list (correct method)
    sys.stdout.write(f"\n🧪 TEST: Training with LIST (correct method)...\n")
    sys.stdout.flush()
    
    class SimpleCallback(callbacks.Callback):
        def on_batch_begin(self, batch, logs=None):
            sys.stdout.write(f"   [BATCH BEGIN] {batch}\n")
            sys.stdout.flush()
        
        def on_batch_end(self, batch, logs=None):
            sys.stdout.write(f"   [BATCH END] {batch}\n")
            sys.stdout.flush()
    
    try:
        sys.stdout.write(f"   Starting fit()...\n")
        sys.stdout.flush()
        
        history = model.fit(
            X_train,
            y_train_list,  # Use list - matches output order by position
            validation_data=(X_val, y_val_list),  # Use list
            epochs=1,
            batch_size=len(X_train),  # One batch
            callbacks=[SimpleCallback()],
            verbose=2
        )
        
        sys.stdout.write(f"   ✅ SUCCESS with list!\n")
        sys.stdout.write(f"   History keys: {list(history.history.keys())}\n")
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(f"   ❌ ERROR: {e}\n")
        traceback.print_exc()
        sys.stdout.flush()


if __name__ == "__main__":
    main()
