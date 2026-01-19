"""Full debug of training process."""

import sys
from pathlib import Path
import numpy as np
import traceback

# Force unbuffered output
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


def debug_training():
    """Debug training step by step."""
    import sys
    sys.stdout.write("=" * 80 + "\n")
    sys.stdout.write("FULL TRAINING DEBUG\n")
    sys.stdout.write("=" * 80 + "\n")
    sys.stdout.flush()
    
    import sys
    
    # Step 1: Load data
    sys.stdout.write("\n[STEP 1] Loading data...\n")
    sys.stdout.flush()
    try:
        df = get_data(limit=200)
        sys.stdout.write(f"✅ Loaded {len(df)} records\n")
        sys.stdout.write(f"   Columns: {list(df.columns[:5])}...\n")
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(f"❌ Error: {e}\n")
        traceback.print_exc()
        sys.stdout.flush()
        return
    
    # Step 2: Prepare features
    print("\n[STEP 2] Preparing features...")
    try:
        df_features = prepare_features(df)
        print(f"✅ Features: {len(df_features.columns)} columns")
        print(f"   Sample columns: {list(df_features.columns[:5])}")
    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()
        return
    
    # Step 3: Prepare sequences
    print("\n[STEP 3] Preparing sequences...")
    try:
        lookback = 10
        forecast_horizons = [1, 24, 168]
        
        X, y_price, y_trend = prepare_sequences(
            df_features,
            target_col='close',
            lookback=lookback,
            forecast_horizons=forecast_horizons
        )
        
        print(f"✅ Sequences created")
        print(f"   X shape: {X.shape}")
        print(f"   y_price shape: {y_price.shape}")
        print(f"   y_trend shape: {y_trend.shape}")
        print(f"   X dtype: {X.dtype}, contains NaN: {np.isnan(X).any()}")
        print(f"   y_price dtype: {y_price.dtype}, contains NaN: {np.isnan(y_price).any()}")
    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()
        return
    
    # Step 4: Split data
    print("\n[STEP 4] Splitting data...")
    try:
        X_train, X_val, X_test, y_price_train, y_price_val, y_price_test = split_data(
            X, y_price, test_size=0.15, val_size=0.15
        )
        print(f"✅ Data split")
        print(f"   Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()
        return
    
    # Step 5: Create model
    print("\n[STEP 5] Creating model...")
    try:
        input_shape = (X_train.shape[1], X_train.shape[2])
        print(f"   Input shape: {input_shape}")
        
        model = create_price_prediction_model(
            input_shape=input_shape,
            forecast_horizons=forecast_horizons,
            lstm_units=[32, 16],
            dropout_rate=0.2
        )
        
        print(f"✅ Model created")
        print(f"   Parameters: {model.count_params():,}")
        print(f"   Outputs: {len(model.outputs)}")
        print(f"   Output names: {[out.name for out in model.outputs]}")
        
        # Test forward pass
        print(f"\n[STEP 5.1] Testing forward pass...")
        test_input = X_train[:1]
        print(f"   Test input shape: {test_input.shape}")
        test_output = model(test_input, training=False)
        print(f"   ✅ Forward pass successful")
        print(f"   Output shapes: {[out.shape for out in test_output]}")
    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()
        return
    
    # Step 6: Prepare targets as LISTS (not dicts) - TensorFlow matches by position
    print("\n[STEP 6] Preparing targets...")
    try:
        y_train_list = [y_price_train[:, i] for i in range(len(forecast_horizons))]
        y_val_list = [y_price_val[:, i] for i in range(len(forecast_horizons))]
        
        print(f"✅ Targets prepared")
        print(f"   Train target shapes: {[v.shape for v in y_train_list]}")
        print(f"   Val target shapes: {[v.shape for v in y_val_list]}")
        print(f"   Contains NaN: {[np.isnan(v).any() for v in y_train_list]}")
    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()
        return
    
    # Step 7: Test single batch training
    sys.stdout.write("\n[STEP 7] Testing single batch training...\n")
    sys.stdout.flush()
    try:
        sys.stdout.write(f"   Training on first batch only...\n")
        sys.stdout.flush()
        batch_X = X_train[:14]  # Use all train data (14 samples)
        batch_y = [v[:14] for v in y_train_list]  # Use list instead of dict
        
        sys.stdout.write(f"   Batch X shape: {batch_X.shape}\n")
        sys.stdout.write(f"   Batch y shapes: {[v.shape for v in batch_y]}\n")
        sys.stdout.flush()
        
        # Test training step manually - skip this, go directly to fit
        sys.stdout.write(f"   Skipping manual training step, going to fit()...\n")
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(f"❌ Error in training step: {e}\n")
        traceback.print_exc()
        sys.stdout.flush()
        return
    
    # Step 8: Test fit with minimal epochs
    sys.stdout.write("\n[STEP 8] Testing model.fit() with 1 epoch...\n")
    sys.stdout.flush()
    try:
        # Custom callback to debug
        class DebugCallback(callbacks.Callback):
            def on_train_begin(self, logs=None):
                sys.stdout.write(f"      [CALLBACK] on_train_begin\n")
                sys.stdout.flush()
            
            def on_epoch_begin(self, epoch, logs=None):
                sys.stdout.write(f"      [CALLBACK] on_epoch_begin({epoch})\n")
                sys.stdout.flush()
            
            def on_batch_begin(self, batch, logs=None):
                sys.stdout.write(f"      [CALLBACK] on_batch_begin({batch})\n")
                sys.stdout.flush()
            
            def on_batch_end(self, batch, logs=None):
                sys.stdout.write(f"      [CALLBACK] on_batch_end({batch})\n")
                if logs:
                    sys.stdout.write(f"         Logs keys: {list(logs.keys())}\n")
                sys.stdout.flush()
            
            def on_epoch_end(self, epoch, logs=None):
                sys.stdout.write(f"      [CALLBACK] on_epoch_end({epoch})\n")
                sys.stdout.flush()
        
        debug_cb = DebugCallback()
        
        sys.stdout.write(f"   Starting fit()...\n")
        sys.stdout.write(f"   Train data: {X_train.shape}\n")
        sys.stdout.write(f"   Train targets: {[v.shape for v in y_train_list]}\n")
        sys.stdout.write(f"   Val data: {X_val.shape}\n")
        sys.stdout.write(f"   This should complete quickly...\n")
        sys.stdout.flush()
        
        history = model.fit(
            X_train,
            y_train_list,  # Use list instead of dict
            validation_data=(X_val, y_val_list),  # Use list instead of dict
            epochs=1,
            batch_size=14,  # Use all data in one batch
            callbacks=[debug_cb],
            verbose=2  # More verbose
        )
        
        sys.stdout.write(f"   ✅ fit() completed!\n")
        sys.stdout.write(f"   History keys: {list(history.history.keys())}\n")
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(f"❌ Error in fit(): {e}\n")
        traceback.print_exc()
        sys.stdout.flush()
        import sys
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("✅ DEBUG COMPLETED - All steps passed!")
    print("=" * 80)


if __name__ == "__main__":
    debug_training()
