"""Ultra-simple test to verify callback works."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.trainer import DetailedTrainingLogger
from tensorflow import keras
from tensorflow.keras import layers, models


def main():
    """Ultra-simple test."""
    print("=" * 80)
    print("ULTRA-SIMPLE CALLBACK TEST")
    print("=" * 80)
    
    # Create minimal model
    print("\n🏗️  Creating minimal model...")
    model = models.Sequential([
        layers.Dense(10, activation='relu', input_shape=(5,)),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    print(f"✅ Model created: {model.count_params()} params")
    
    # Create minimal data
    print("\n📊 Creating minimal data...")
    X_train = np.random.rand(100, 5)
    y_train = np.random.rand(100, 1)
    X_val = np.random.rand(20, 5)
    y_val = np.random.rand(20, 1)
    print(f"✅ Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Create callback
    callback = DetailedTrainingLogger(model_name="Simple Test Model")
    
    print("\n🚀 Starting training...")
    print("=" * 80)
    
    # Train with callback
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=2,
        batch_size=10,  # 10 batches per epoch
        callbacks=[callback],
        verbose=0  # Disable TensorFlow output
    )
    
    print("\n" + "=" * 80)
    print("✅ TEST COMPLETED!")
    print("=" * 80)
    print(f"Final loss: {history.history['loss'][-1]:.6f}")
    print(f"Final val_loss: {history.history['val_loss'][-1]:.6f}")


if __name__ == "__main__":
    main()
