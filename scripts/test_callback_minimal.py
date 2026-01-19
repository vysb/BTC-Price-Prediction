"""Test minimal callback."""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tensorflow import keras
from tensorflow.keras import layers, models, callbacks

# Minimal callback
class MinCallback(callbacks.Callback):
    def on_batch_end(self, batch, logs=None):
        print(f'BATCH {batch} END', flush=True)

model = models.Sequential([layers.Dense(1, input_shape=(3,))])
model.compile('adam', 'mse')

X = np.random.rand(20, 3)
y = np.random.rand(20, 1)

print('Starting...', flush=True)
history = model.fit(X, y, epochs=1, batch_size=5, callbacks=[MinCallback()], verbose=0)
print('Done!', flush=True)
