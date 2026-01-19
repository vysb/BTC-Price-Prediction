"""Model training module."""

# CRITICAL: Configure TensorFlow BEFORE importing to avoid MPS/GPU issues
# MPS (Metal Performance Shaders) on macOS can cause training to hang
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Disable CUDA
# Note: Must be set before importing tensorflow

from pathlib import Path
from typing import Tuple, Optional, Dict
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Now import tensorflow after setting environment variables
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks
import time
from datetime import datetime

# Configure TensorFlow to use CPU only to avoid MPS hanging issues
try:
    # Disable GPU/MPS explicitly after import
    tf.config.set_visible_devices([], 'GPU')
except (AttributeError, ValueError):
    pass

try:
    # Disable MPS on macOS
    tf.config.set_visible_devices([], 'MPS')
except (AttributeError, ValueError):
    pass

from app.models import create_combined_model
from app.features import prepare_features, prepare_sequences
from app.model_metadata import save_model_metadata


class DetailedTrainingLogger(callbacks.Callback):
    """Custom callback for detailed training logging - simplified to avoid hanging."""
    
    def __init__(self, model_name: str = "Model"):
        super().__init__()
        self.model_name = model_name
        self.epoch_start_time = None
        self.training_start_time = None
        
    def on_train_begin(self, logs=None):
        self.training_start_time = time.time()
        try:
            params = getattr(self, 'params', {})
            print(f"\n{'='*80}")
            print(f"🚀 Starting training: {self.model_name}")
            print(f"{'='*80}")
            print(f"📊 Training samples: {params.get('samples', 'N/A')}")
            print(f"📦 Batch size: {params.get('batch_size', 'N/A')}")
            print(f"🔄 Steps per epoch: {params.get('steps', 'N/A')}")
            print(f"⏱️  Total epochs: {params.get('epochs', 'N/A')}")
            print(f"{'='*80}\n", flush=True)
        except Exception:
            print(f"\n🚀 Starting training: {self.model_name}\n", flush=True)
        
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()
        try:
            params = getattr(self, 'params', {})
            epochs_total = params.get('epochs', 'N/A')
            steps_total = params.get('steps', 'N/A')
            print(f"\n{'─'*80}")
            print(f"📈 EPOCH {epoch + 1}/{epochs_total}")
            print(f"{'─'*80}")
            print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"🔄 Processing {steps_total} batches...")
            print(f"{'─'*80}", flush=True)
        except Exception:
            print(f"\n📈 EPOCH {epoch + 1}\n", flush=True)
    
    def on_batch_begin(self, batch, logs=None):
        pass
        
    def on_batch_end(self, batch, logs=None):
        """Completely disabled to avoid any blocking issues."""
        pass
        
    def on_epoch_end(self, epoch, logs=None):
        epoch_time = time.time() - self.epoch_start_time
        epoch_minutes = epoch_time / 60
        
        # Get params for batch info
        params = getattr(self, 'params', {})
        total_steps = params.get('steps', 'N/A') if params else 'N/A'
        batch_size = params.get('batch_size', 'N/A') if params else 'N/A'
        
        print(f"\n✅ Epoch {epoch + 1} completed in {epoch_minutes:.2f} minutes ({epoch_time:.1f}s)")
        print(f"📊 Processed {total_steps} batches (batch_size: {batch_size})")
        
        print(f"\n📊 Training Metrics:")
        
        # Separate losses and other metrics
        loss_keys = [k for k in logs.keys() if 'loss' in k.lower() and not k.startswith('val_')]
        metric_keys = [k for k in logs.keys() if k not in loss_keys and not k.startswith('val_')]
        val_loss_keys = [k for k in logs.keys() if 'loss' in k.lower() and k.startswith('val_')]
        val_metric_keys = [k for k in logs.keys() if k.startswith('val_') and k not in val_loss_keys]
        
        # Print training losses
        if loss_keys:
            print(f"   Training Losses:")
            for key in sorted(loss_keys):
                value = logs[key]
                print(f"      {key}: {value:.6f}")
        
        # Print training metrics
        if metric_keys:
            print(f"   Training Metrics:")
            for key in sorted(metric_keys):
                value = logs[key]
                print(f"      {key}: {value:.6f}")
        
        # Print validation losses
        if val_loss_keys:
            print(f"   Validation Losses:")
            for key in sorted(val_loss_keys):
                value = logs[key]
                print(f"      {key}: {value:.6f}")
        
        # Print validation metrics
        if val_metric_keys:
            print(f"   Validation Metrics:")
            for key in sorted(val_metric_keys):
                value = logs[key]
                print(f"      {key}: {value:.6f}")
        
        # Calculate and show improvement
        if epoch > 0:
            # Try to find main loss key (usually first loss or val_loss)
            main_loss_key = None
            if val_loss_keys:
                main_loss_key = val_loss_keys[0]  # Prefer validation loss
            elif loss_keys:
                main_loss_key = loss_keys[0]
            
            if main_loss_key and hasattr(self, 'prev_loss'):
                improvement = ((self.prev_loss - logs[main_loss_key]) / self.prev_loss) * 100
                if improvement > 0:
                    print(f"\n   📈 {main_loss_key} improved by {improvement:.2f}%")
                else:
                    print(f"\n   📉 {main_loss_key} increased by {abs(improvement):.2f}%")
                self.prev_loss = logs[main_loss_key]
            else:
                if main_loss_key:
                    self.prev_loss = logs[main_loss_key]
        
        print(f"{'─'*80}", flush=True)
        
    def on_train_end(self, logs=None):
        total_time = time.time() - self.training_start_time if self.training_start_time else 0
        print(f"\n{'='*80}")
        print(f"✅ Training completed: {self.model_name}")
        print(f"⏱️  Total training time: {total_time/60:.2f} minutes ({total_time:.1f}s)")
        print(f"{'='*80}\n")


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train, validation, and test sets.
    
    Args:
        X: Input features
        y: Target values
        test_size: Proportion of data for test set
        val_size: Proportion of data for validation set (from remaining after test)
        random_state: Random seed
        
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # First split: train+val and test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=False
    )
    
    # Second split: train and val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, shuffle=False
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_price_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    forecast_horizons: list = [1, 24, 168],
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 10,
    model_dir: Optional[Path] = None
) -> Tuple[keras.Model, Dict]:
    # Convert to float32 for better TensorFlow performance and to avoid hanging issues
    X_train = X_train.astype(np.float32)
    X_val = X_val.astype(np.float32)
    y_train = y_train.astype(np.float32)
    y_val = y_val.astype(np.float32)
    """Train price prediction model.
    
    Args:
        X_train: Training features
        y_train: Training targets (prices)
        X_val: Validation features
        y_val: Validation targets
        forecast_horizons: List of forecast horizons
        epochs: Maximum number of epochs
        batch_size: Batch size for training
        patience: Early stopping patience
        model_dir: Directory to save model
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    input_shape = (X_train.shape[1], X_train.shape[2])
    
    # Create model
    model = create_combined_model(
        input_shape=input_shape,
        forecast_horizons=forecast_horizons
    )[0]  # Price model
    
    # Prepare targets as LIST (not dict) - TensorFlow matches by position for multi-output
    y_train_list = [y_train[:, i] for i in range(len(forecast_horizons))]
    y_val_list = [y_val[:, i] for i in range(len(forecast_horizons))]
    
    # Use first horizon for monitoring (use output index 0)
    monitor_output_idx = 0
    
    # Callbacks - DetailedTrainingLogger disabled due to hanging issues on macOS
    # Using only standard TensorFlow callbacks
    callback_list = [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    if model_dir:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        callback_list.append(
            callbacks.ModelCheckpoint(
                filepath=str(model_dir / 'price_model_best.h5'),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        )
    
    # Train model with verbose=1 to see TensorFlow's progress
    print(f"\n🚀 Training price model: {epochs} epochs, batch_size={batch_size}")
    print(f"📊 Training samples: {len(X_train)}, Validation samples: {len(X_val)}\n")
    
    history = model.fit(
        X_train,
        y_train_list,
        validation_data=(X_val, y_val_list),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callback_list,
        verbose=1
    )
    
    # Save final model
    if model_dir:
        model.save(str(model_dir / 'price_model_final.h5'))
    
    return model, history.history


def train_trend_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    forecast_horizons: list = [1, 24, 168],
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 10,
    model_dir: Optional[Path] = None
) -> Tuple[keras.Model, Dict]:
    # Convert to float32 for better TensorFlow performance and to avoid hanging issues
    X_train = X_train.astype(np.float32)
    X_val = X_val.astype(np.float32)
    y_train = y_train.astype(np.float32)
    y_val = y_val.astype(np.float32)
    """Train trend prediction model.
    
    Args:
        X_train: Training features
        y_train: Training targets (trends: 0 or 1)
        X_val: Validation features
        y_val: Validation targets
        forecast_horizons: List of forecast horizons
        epochs: Maximum number of epochs
        batch_size: Batch size for training
        patience: Early stopping patience
        model_dir: Directory to save model
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    input_shape = (X_train.shape[1], X_train.shape[2])
    
    # Create model
    model = create_combined_model(
        input_shape=input_shape,
        forecast_horizons=forecast_horizons
    )[1]  # Trend model
    
    # Prepare targets as LIST (not dict) - TensorFlow matches by position for multi-output
    y_train_list = [y_train[:, i] for i in range(len(forecast_horizons))]
    y_val_list = [y_val[:, i] for i in range(len(forecast_horizons))]
    
    # Use first horizon for monitoring (use output index 0)
    monitor_output_idx = 0
    
    # Callbacks - DetailedTrainingLogger disabled due to hanging issues on macOS
    # Using only standard TensorFlow callbacks
    callback_list = [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    if model_dir:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        callback_list.append(
            callbacks.ModelCheckpoint(
                filepath=str(model_dir / 'trend_model_best.h5'),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        )
    
    # Train model with verbose=1 to see TensorFlow's progress
    print(f"\n🚀 Training trend model: {epochs} epochs, batch_size={batch_size}")
    print(f"📊 Training samples: {len(X_train)}, Validation samples: {len(X_val)}\n")
    
    history = model.fit(
        X_train,
        y_train_list,
        validation_data=(X_val, y_val_list),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callback_list,
        verbose=1
    )
    
    # Save final model
    if model_dir:
        model.save(str(model_dir / 'trend_model_final.h5'))
    
    return model, history.history


def train_models(
    df: pd.DataFrame,
    target_col: str = 'close',
    lookback: int = 60,
    forecast_horizons: list = [1, 24, 168],
    test_size: float = 0.15,
    val_size: float = 0.15,
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 10,
    model_dir: Optional[Path] = None,
    training_platform: str = "local"
) -> Tuple[keras.Model, keras.Model, Dict]:
    """Train both price and trend prediction models.
    
    Args:
        df: DataFrame with features
        target_col: Target column name
        lookback: Number of time steps to look back
        forecast_horizons: List of forecast horizons in hours
        test_size: Proportion of data for test set
        val_size: Proportion of data for validation set
        epochs: Maximum number of epochs
        batch_size: Batch size for training
        patience: Early stopping patience
        model_dir: Directory to save models
        
    Returns:
        Tuple of (price_model, trend_model, training_info)
    """
    # Prepare features
    print("Preparing features...")
    df_features = prepare_features(df)
    
    # Prepare sequences
    print("Preparing sequences...")
    X, y_price, y_trend = prepare_sequences(
        df_features,
        target_col=target_col,
        lookback=lookback,
        forecast_horizons=forecast_horizons
    )
    
    print(f"Created {len(X)} sequences")
    print(f"Input shape: {X.shape}")
    print(f"Price targets shape: {y_price.shape}")
    print(f"Trend targets shape: {y_trend.shape}")
    
    # Split data
    print("Splitting data...")
    X_train, X_val, X_test, y_price_train, y_price_val, y_price_test = split_data(
        X, y_price, test_size=test_size, val_size=val_size
    )
    _, _, _, y_trend_train, y_trend_val, y_trend_test = split_data(
        X, y_trend, test_size=test_size, val_size=val_size
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Train price model
    print("\nTraining price prediction model...")
    price_model, price_history = train_price_model(
        X_train, y_price_train,
        X_val, y_price_val,
        forecast_horizons=forecast_horizons,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        model_dir=model_dir
    )
    
    # Train trend model
    print("\nTraining trend prediction model...")
    trend_model, trend_history = train_trend_model(
        X_train, y_trend_train,
        X_val, y_trend_val,
        forecast_horizons=forecast_horizons,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        model_dir=model_dir
    )
    
    training_info = {
        'price_history': price_history,
        'trend_history': trend_history,
        'test_data': {
            'X_test': X_test,
            'y_price_test': y_price_test,
            'y_trend_test': y_trend_test
        }
    }
    
    # Save model metadata
    if model_dir:
        model_dir = Path(model_dir)
        
        # Get information about the last record used in ALL data (train+val+test)
        # Sequences are created from df_features starting at index 'lookback'
        # Each sequence needs lookback steps + up to max_horizon future steps
        max_horizon = max(forecast_horizons)
        total_sequences = len(X)  # All sequences (train+val+test)
        
        # The last sequence index
        last_sequence_idx = total_sequences - 1
        
        # The last record needed for the last sequence in original df:
        # - Sequences start at df index 'lookback'
        # - Last sequence is at index: lookback + last_sequence_idx in df_features
        # - But we need max_horizon future steps for targets
        # - So last record index: lookback + last_sequence_idx + max_horizon - 1
        last_original_idx = lookback + last_sequence_idx + max_horizon - 1
        
        # Ensure we don't go beyond df length
        if last_original_idx >= len(df):
            last_original_idx = len(df) - 1
        
        # Get actual last record info from original dataframe
        last_record = df.iloc[last_original_idx]
        last_timestamp = int(last_record['time']) if 'time' in last_record else None
        first_record = df.iloc[0]
        first_timestamp = int(first_record['time']) if 'time' in first_record else None
        
        training_config = {
            'epochs': epochs,
            'batch_size': batch_size,
            'patience': patience,
            'lookback': lookback,
            'forecast_horizons': forecast_horizons,
            'test_size': test_size,
            'val_size': val_size,
            'target_col': target_col,
        }
        
        data_info = {
            'record_count': len(df),
            'last_timestamp': last_timestamp,
            'last_record_index': int(last_original_idx),
            'first_timestamp': first_timestamp,
            'first_record_index': 0,
            'sequences_count': len(X),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
        }
        
        metadata_path = save_model_metadata(
            model_dir=model_dir,
            training_config=training_config,
            data_info=data_info,
            training_platform=training_platform
        )
        print(f"\n✅ Model metadata saved to {metadata_path}")
    
    return price_model, trend_model, training_info
