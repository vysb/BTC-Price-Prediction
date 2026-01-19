"""Test if callback causes hang."""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tensorflow import keras
from tensorflow.keras import layers, models, callbacks

# Ultra-minimal callback
class MinCallback(callbacks.Callback):
    def on_batch_end(self, batch, logs=None):
        print(f'BATCH {batch} END', flush=True)
        sys.stdout.flush()

# Test with our DetailedTrainingLogger
from app.trainer import DetailedTrainingLogger

print("Test 1: Minimal callback", flush=True)
model1 = models.Sequential([layers.Dense(1, input_shape=(3,))])
model1.compile('adam', 'mse')
X = np.random.rand(20, 3)
y = np.random.rand(20, 1)
history1 = model1.fit(X, y, epochs=1, batch_size=5, callbacks=[MinCallback()], verbose=0)
print("Test 1 DONE", flush=True)

print("\nTest 2: Our DetailedTrainingLogger", flush=True)
model2 = models.Sequential([layers.Dense(1, input_shape=(3,))])
model2.compile('adam', 'mse')
cb = DetailedTrainingLogger('Test Model')
print("Starting fit...", flush=True)
history2 = model2.fit(X, y, epochs=1, batch_size=5, callbacks=[cb], verbose=0)
print("Test 2 DONE", flush=True)

print("\nAll tests completed!", flush=True)
