"""Prediction module for BTC price and trend forecasting."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from tensorflow import keras

from app.features import prepare_features
from app.database import get_data
from app.model_metadata import get_data_for_prediction, load_model_metadata, validate_metadata


def load_models(model_dir: Path) -> Tuple[keras.Model, keras.Model]:
    """Load trained price and trend models.
    
    Args:
        model_dir: Directory containing saved models
        
    Returns:
        Tuple of (price_model, trend_model)
    """
    model_dir = Path(model_dir)
    
    price_model_path = model_dir / 'price_model_best.h5'
    trend_model_path = model_dir / 'trend_model_best.h5'
    
    if not price_model_path.exists():
        price_model_path = model_dir / 'price_model_final.h5'
    if not trend_model_path.exists():
        trend_model_path = model_dir / 'trend_model_final.h5'
    
    if not price_model_path.exists():
        raise FileNotFoundError(f"Price model not found in {model_dir}")
    if not trend_model_path.exists():
        raise FileNotFoundError(f"Trend model not found in {model_dir}")
    
    # Load models with compile=False to avoid version compatibility issues
    # Models were saved on Modal with potentially different Keras version
    # For prediction/inference, compilation is not needed
    price_model = keras.models.load_model(str(price_model_path), compile=False)
    trend_model = keras.models.load_model(str(trend_model_path), compile=False)
    
    return price_model, trend_model


def prepare_prediction_input(
    df: pd.DataFrame,
    lookback: int = 60,
    target_col: str = 'close'
) -> np.ndarray:
    """Prepare input data for prediction.
    
    Args:
        df: DataFrame with features
        lookback: Number of time steps to look back
        target_col: Target column name (for exclusion)
        
    Returns:
        Prepared input array for model
    """
    # Prepare features
    df_features = prepare_features(df)
    
    # Select feature columns
    exclude_cols = ['time', target_col, 'id', 'created_at']
    feature_cols = [col for col in df_features.columns if col not in exclude_cols]
    
    if len(feature_cols) == 0:
        raise ValueError("No feature columns found")
    
    # Get last 'lookback' rows
    if len(df_features) < lookback:
        raise ValueError(f"Not enough data. Need at least {lookback} rows, got {len(df_features)}")
    
    # Normalize features (using min/max from available data)
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    df_scaled = df_features.copy()
    df_scaled[feature_cols] = scaler.fit_transform(df_features[feature_cols])
    
    # Get last sequence
    sequence = df_scaled[feature_cols].iloc[-lookback:].values
    
    # Reshape for model input: (1, lookback, n_features)
    sequence = sequence.reshape(1, lookback, len(feature_cols))
    
    return sequence


def predict_price(
    model: keras.Model,
    X: np.ndarray,
    forecast_horizons: list = [1, 24, 168]
) -> Dict[str, float]:
    """Predict prices for different horizons.
    
    Args:
        model: Trained price prediction model
        X: Input sequence
        forecast_horizons: List of forecast horizons in hours
        
    Returns:
        Dictionary with predictions for each horizon
    """
    predictions = model.predict(X, verbose=0)
    
    result = {}
    for i, horizon in enumerate(forecast_horizons):
        # Handle different output shapes
        pred_array = predictions[i]
        if pred_array.ndim > 1:
            pred_value = float(pred_array[0, 0] if pred_array.shape[1] > 0 else pred_array[0])
        else:
            pred_value = float(pred_array[0])
        result[f'price_{horizon}h'] = pred_value
    
    return result


def predict_trend(
    model: keras.Model,
    X: np.ndarray,
    forecast_horizons: list = [1, 24, 168]
) -> Dict[str, Tuple[int, float]]:
    """Predict trends for different horizons.
    
    Args:
        model: Trained trend prediction model
        X: Input sequence
        forecast_horizons: List of forecast horizons in hours
        
    Returns:
        Dictionary with (trend_class, probability) for each horizon
    """
    predictions = model.predict(X, verbose=0)
    
    result = {}
    for i, horizon in enumerate(forecast_horizons):
        # Handle different output shapes
        pred_array = predictions[i]
        if pred_array.ndim > 1:
            prob = float(pred_array[0, 0] if pred_array.shape[1] > 0 else pred_array[0])
        else:
            prob = float(pred_array[0])
        trend_class = 1 if prob >= 0.5 else 0
        result[f'trend_{horizon}h'] = (trend_class, prob)
    
    return result


def predict(
    df: pd.DataFrame,
    price_model: keras.Model,
    trend_model: keras.Model,
    lookback: int = 60,
    forecast_horizons: list = [1, 24, 168],
    target_col: str = 'close'
) -> Dict:
    """Make predictions for price and trend.
    
    Args:
        df: DataFrame with historical data
        price_model: Trained price prediction model
        trend_model: Trained trend prediction model
        lookback: Number of time steps to look back
        forecast_horizons: List of forecast horizons in hours
        target_col: Target column name
        
    Returns:
        Dictionary with predictions
    """
    # Prepare input
    X = prepare_prediction_input(df, lookback=lookback, target_col=target_col)
    
    # Get current price
    current_price = float(df[target_col].iloc[-1])
    
    # Predict prices
    price_predictions = predict_price(price_model, X, forecast_horizons)
    
    # Predict trends
    trend_predictions = predict_trend(trend_model, X, forecast_horizons)
    
    # Format results
    result = {
        'current_price': current_price,
        'predictions': {}
    }
    
    for horizon in forecast_horizons:
        price_key = f'price_{horizon}h'
        trend_key = f'trend_{horizon}h'
        
        predicted_price = price_predictions[price_key]
        trend_class, trend_prob = trend_predictions[trend_key]
        
        price_change = predicted_price - current_price
        price_change_pct = (price_change / current_price) * 100
        
        result['predictions'][f'{horizon}h'] = {
            'price': predicted_price,
            'price_change': price_change,
            'price_change_pct': price_change_pct,
            'trend': 'up' if trend_class == 1 else 'down',
            'trend_probability': trend_prob
        }
    
    return result


def predict_from_database(
    price_model: keras.Model,
    trend_model: keras.Model,
    model_dir: Optional[Path] = None,
    lookback: Optional[int] = None,
    forecast_horizons: list = [1, 24, 168],
    limit: Optional[int] = None,
    target_col: str = 'close'
) -> Dict:
    """Make predictions using data from database.
    
    If model_dir is provided and contains metadata, uses metadata to ensure
    no overlap with training data. Otherwise uses all available data.
    
    Args:
        price_model: Trained price prediction model
        trend_model: Trained trend prediction model
        model_dir: Directory containing model metadata (optional)
        lookback: Number of time steps to look back (if None, uses from metadata)
        forecast_horizons: List of forecast horizons in hours
        limit: Maximum number of rows to fetch (DEPRECATED: ignored if metadata exists)
        target_col: Target column name
        
    Returns:
        Dictionary with predictions
    """
    from pathlib import Path
    
    # If model_dir is provided, try to use metadata
    if model_dir is not None:
        model_dir = Path(model_dir)
        metadata = load_model_metadata(model_dir)
        
        if metadata is not None:
            # Use metadata to get data after training period
            training_config = metadata.get('training_config', {})
            if lookback is None:
                lookback = training_config.get('lookback', 60)
            
            df, metadata_info = get_data_for_prediction(
                model_dir=model_dir,
                from_database_func=get_data,
                lookback=lookback
            )
            
            if metadata_info:
                print(f"📊 Using data after training period:")
                print(f"   Training ended at index: {metadata_info['training_last_index']}")
                print(f"   Prediction starts at index: {metadata_info['prediction_start_index']}")
                print(f"   Available records for prediction: {metadata_info['prediction_records']}")
        else:
            # No metadata - use all data (backward compatibility)
            df = get_data(limit=limit)
            if lookback is None:
                lookback = 60
    else:
        # No model_dir - use all data (backward compatibility)
        df = get_data(limit=limit)
        if lookback is None:
            lookback = 60
    
    if len(df) < lookback:
        raise ValueError(
            f"Not enough data in database. Need at least {lookback} rows, got {len(df)}"
        )
    
    # Make predictions
    return predict(
        df=df,
        price_model=price_model,
        trend_model=trend_model,
        lookback=lookback,
        forecast_horizons=forecast_horizons,
        target_col=target_col
    )
