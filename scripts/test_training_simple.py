"""Minimal test to debug training hang."""

# Force CPU before any imports
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

print(f"TensorFlow version: {tf.__version__}")
print(f"Available devices: {tf.config.list_physical_devices()}")

# Simple multi-output model
inputs = layers.Input(shape=(10, 57))
x = layers.LSTM(32, return_sequences=False)(inputs)
x = layers.Dense(16, activation='relu')(x)
out1 = layers.Dense(1, name='price_1h')(x)
out2 = layers.Dense(1, name='price_24h')(x)
out3 = layers.Dense(1, name='price_168h')(x)

model = keras.Model(inputs=inputs, outputs=[out1, out2, out3])
model.compile(optimizer='adam', loss=['mse']*3, metrics=['mae']*3)

# Generate test data
X = np.random.rand(32, 10, 57).astype(np.float32)
y1 = np.random.rand(32).astype(np.float32)
y2 = np.random.rand(32).astype(np.float32)
y3 = np.random.rand(32).astype(np.float32)

print("\nTesting without callbacks...")
history = model.fit(
    X, [y1, y2, y3],
    epochs=1,
    batch_size=16,
    callbacks=[],
    verbose=1
)
print("✅ SUCCESS without callbacks!")

# Test with minimal callback
class MinimalCallback(callbacks.Callback):
    def on_batch_end(self, batch, logs=None):
        print(f"  Batch {batch} end", flush=True)

print("\nTesting with minimal callback...")
model2 = keras.models.clone_model(model)
model2.set_weights(model.get_weights())
model2.compile(optimizer='adam', loss=['mse']*3, metrics=['mae']*3)

history2 = model2.fit(
    X, [y1, y2, y3],
    epochs=1,
    batch_size=16,
    callbacks=[MinimalCallback()],
    verbose=0
)
print("✅ SUCCESS with minimal callback!")
