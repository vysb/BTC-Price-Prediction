"""LSTM models for BTC price and trend prediction."""

from typing import Tuple, Optional
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks


def create_price_prediction_model(
    input_shape: Tuple[int, int],
    forecast_horizons: list = [1, 24, 168],
    lstm_units: list = [128, 64],
    dropout_rate: float = 0.2
) -> keras.Model:
    """Create LSTM model for price prediction (regression).
    
    Args:
        input_shape: Shape of input data (timesteps, features)
        forecast_horizons: List of forecast horizons [1h, 24h, 168h]
        lstm_units: Number of units in each LSTM layer
        dropout_rate: Dropout rate for regularization
        
    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=input_shape)
    
    # First LSTM layer
    x = layers.LSTM(
        lstm_units[0],
        return_sequences=len(lstm_units) > 1,
        dropout=dropout_rate,
        recurrent_dropout=dropout_rate
    )(inputs)
    
    # Additional LSTM layers
    for i, units in enumerate(lstm_units[1:], 1):
        is_last = i == len(lstm_units) - 1
        x = layers.LSTM(
            units,
            return_sequences=not is_last,
            dropout=dropout_rate,
            recurrent_dropout=dropout_rate
        )(x)
    
    # Dense layers
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(32, activation='relu')(x)
    
    # Multi-output for different horizons
    outputs = []
    for horizon in forecast_horizons:
        output = layers.Dense(1, name=f'price_{horizon}h')(x)
        outputs.append(output)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    
    # Compile model - use list for loss/metrics (matches output order)
    # For multi-output, TensorFlow matches by position, not by name
    loss_list = ['mse'] * len(forecast_horizons)
    metrics_list = ['mae'] * len(forecast_horizons)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=loss_list,  # Use list instead of dict
        metrics=metrics_list  # Use list instead of dict
    )
    
    return model


def create_trend_prediction_model(
    input_shape: Tuple[int, int],
    forecast_horizons: list = [1, 24, 168],
    lstm_units: list = [128, 64],
    dropout_rate: float = 0.2
) -> keras.Model:
    """Create LSTM model for trend prediction (classification).
    
    Args:
        input_shape: Shape of input data (timesteps, features)
        forecast_horizons: List of forecast horizons [1h, 24h, 168h]
        lstm_units: Number of units in each LSTM layer
        dropout_rate: Dropout rate for regularization
        
    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=input_shape)
    
    # First LSTM layer
    x = layers.LSTM(
        lstm_units[0],
        return_sequences=len(lstm_units) > 1,
        dropout=dropout_rate,
        recurrent_dropout=dropout_rate
    )(inputs)
    
    # Additional LSTM layers
    for i, units in enumerate(lstm_units[1:], 1):
        is_last = i == len(lstm_units) - 1
        x = layers.LSTM(
            units,
            return_sequences=not is_last,
            dropout=dropout_rate,
            recurrent_dropout=dropout_rate
        )(x)
    
    # Dense layers
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(32, activation='relu')(x)
    
    # Multi-output for different horizons (binary classification)
    outputs = []
    for horizon in forecast_horizons:
        output = layers.Dense(1, activation='sigmoid', name=f'trend_{horizon}h')(x)
        outputs.append(output)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    
    # Compile model - use list for loss/metrics (matches output order)
    # For multi-output, TensorFlow matches by position, not by name
    loss_list = ['binary_crossentropy'] * len(forecast_horizons)
    metrics_list = ['accuracy'] * len(forecast_horizons)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=loss_list,  # Use list instead of dict
        metrics=metrics_list  # Use list instead of dict
    )
    
    return model


def create_combined_model(
    input_shape: Tuple[int, int],
    forecast_horizons: list = [1, 24, 168],
    lstm_units: list = [128, 64],
    dropout_rate: float = 0.2
) -> Tuple[keras.Model, keras.Model]:
    """Create both price and trend prediction models.
    
    Args:
        input_shape: Shape of input data (timesteps, features)
        forecast_horizons: List of forecast horizons [1h, 24h, 168h]
        lstm_units: Number of units in each LSTM layer
        dropout_rate: Dropout rate for regularization
        
    Returns:
        Tuple of (price_model, trend_model)
    """
    price_model = create_price_prediction_model(
        input_shape=input_shape,
        forecast_horizons=forecast_horizons,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate
    )
    
    trend_model = create_trend_prediction_model(
        input_shape=input_shape,
        forecast_horizons=forecast_horizons,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate
    )
    
    return price_model, trend_model
