"""Ultra simple test to verify callback works."""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.trainer import DetailedTrainingLogger
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks

# Force unbuffered
sys.stdout = sys.__stdout__
sys.stderr = sys.__stderr__

def main():
    sys.stdout.write("=" * 80 + "\n")
    sys.stdout.write("ULTRA SIMPLE TEST\n")
    sys.stdout.write("=" * 80 + "\n")
    sys.stdout.flush()
    
    # Create minimal model
    model = models.Sequential([
        layers.Dense(5, activation='relu', input_shape=(3,)),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    # Create minimal data
    X = np.random.rand(20, 3).astype(np.float32)
    y = np.random.rand(20, 1).astype(np.float32)
    
    sys.stdout.write(f"Data: X={X.shape}, y={y.shape}\n")
    sys.stdout.flush()
    
    # Create callback
    cb = DetailedTrainingLogger("Simple Model")
    
    sys.stdout.write("Starting fit()...\n")
    sys.stdout.flush()
    
    try:
        history = model.fit(
            X, y,
            epochs=2,
            batch_size=5,  # 4 batches per epoch
            callbacks=[cb],
            verbose=0
        )
        
        sys.stdout.write("✅ SUCCESS!\n")
        sys.stdout.write(f"History: {list(history.history.keys())}\n")
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(f"❌ ERROR: {e}\n")
        import traceback
        traceback.print_exc()
        sys.stdout.flush()

if __name__ == "__main__":
    main()
