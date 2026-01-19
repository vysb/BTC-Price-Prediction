"""Model metadata management for tracking training configuration and data boundaries."""

import json
from pathlib import Path
from typing import Dict, Optional, Any
from datetime import datetime
import pandas as pd


def save_model_metadata(
    model_dir: Path,
    training_config: Dict[str, Any],
    data_info: Dict[str, Any],
    training_platform: str = "local"
) -> Path:
    """Save model metadata to JSON file.
    
    Args:
        model_dir: Directory where models are saved
        training_config: Training configuration (epochs, batch_size, lookback, etc.)
        data_info: Information about training data (last timestamp, record count, etc.)
        training_platform: Platform where training was performed ("local" or "modal")
        
    Returns:
        Path to saved metadata file
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = {
        "created_at": datetime.now().isoformat(),
        "training_platform": training_platform,
        "training_config": training_config,
        "data_info": data_info,
    }
    
    metadata_path = model_dir / "model_metadata.json"
    
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    return metadata_path


def load_model_metadata(model_dir: Path) -> Optional[Dict[str, Any]]:
    """Load model metadata from JSON file.
    
    Args:
        model_dir: Directory containing model files
        
    Returns:
        Metadata dictionary or None if file doesn't exist
    """
    model_dir = Path(model_dir)
    metadata_path = model_dir / "model_metadata.json"
    
    if not metadata_path.exists():
        return None
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    return metadata


def get_training_data_boundary(model_dir: Path) -> Optional[Dict[str, Any]]:
    """Get the last timestamp and record info used for training.
    
    Args:
        model_dir: Directory containing model metadata
        
    Returns:
        Dictionary with 'last_timestamp', 'last_record_index', 'record_count' or None
    """
    metadata = load_model_metadata(model_dir)
    
    if metadata is None:
        return None
    
    data_info = metadata.get('data_info', {})
    
    return {
        'last_timestamp': data_info.get('last_timestamp'),
        'last_record_index': data_info.get('last_record_index'),
        'record_count': data_info.get('record_count'),
        'first_timestamp': data_info.get('first_timestamp'),
        'first_record_index': data_info.get('first_record_index', 0),
    }


def get_training_config(model_dir: Path) -> Optional[Dict[str, Any]]:
    """Get training configuration from metadata.
    
    Args:
        model_dir: Directory containing model metadata
        
    Returns:
        Training configuration dictionary or None
    """
    metadata = load_model_metadata(model_dir)
    
    if metadata is None:
        return None
    
    return metadata.get('training_config', {})


def validate_metadata(model_dir: Path, required_fields: list = None) -> tuple[bool, Optional[str]]:
    """Validate that metadata exists and contains required fields.
    
    Args:
        model_dir: Directory containing model metadata
        required_fields: List of required field paths (e.g., ['training_config.epochs', 'data_info.last_timestamp'])
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    metadata = load_model_metadata(model_dir)
    
    if metadata is None:
        return False, f"Model metadata not found in {model_dir}. Models may need to be retrained."
    
    if required_fields is None:
        required_fields = [
            'training_config.lookback',
            'data_info.last_timestamp',
            'data_info.record_count'
        ]
    
    for field_path in required_fields:
        keys = field_path.split('.')
        value = metadata
        try:
            for key in keys:
                value = value[key]
            if value is None:
                return False, f"Required field '{field_path}' is None in metadata"
        except KeyError:
            return False, f"Required field '{field_path}' not found in metadata"
    
    return True, None


def get_data_for_prediction(
    model_dir: Path,
    from_database_func,
    lookback: Optional[int] = None
) -> tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Get data for prediction, ensuring no overlap with training data.
    
    Args:
        model_dir: Directory containing model metadata
        from_database_func: Function to get data from database (e.g., get_data)
        lookback: Lookback window size (if None, uses from metadata)
        
    Returns:
        Tuple of (dataframe, metadata_info)
    """
    metadata = load_model_metadata(model_dir)
    
    if metadata is None:
        # No metadata - use all data (backward compatibility)
        return from_database_func(limit=None), None
    
    data_info = metadata.get('data_info', {})
    training_config = metadata.get('training_config', {})
    
    # Get last timestamp used in training
    last_training_timestamp = data_info.get('last_timestamp')
    last_training_index = data_info.get('last_record_index')
    
    if lookback is None:
        lookback = training_config.get('lookback', 60)
    
    if last_training_timestamp is not None:
        # Get data AFTER training period
        # We need at least 'lookback' records after training period
        all_data = from_database_func(limit=None)
        
        if len(all_data) == 0:
            raise ValueError("No data in database")
        
        # Find index of last training record
        if 'time' in all_data.columns:
            if last_training_index is not None and last_training_index < len(all_data):
                # Use index if available (most reliable)
                prediction_start_idx = last_training_index + 1
            else:
                # Find by timestamp
                matching_idx = all_data[all_data['time'] == last_training_timestamp].index
                if len(matching_idx) > 0:
                    prediction_start_idx = matching_idx[-1] + 1
                else:
                    # Fallback: find closest timestamp >= last_training_timestamp
                    future_data = all_data[all_data['time'] > last_training_timestamp]
                    if len(future_data) > 0:
                        prediction_start_idx = future_data.index[0]
                    else:
                        # No future data - this is an error
                        raise ValueError(
                            f"No data available after training timestamp {last_training_timestamp}"
                        )
        else:
            # No time column - use index
            if last_training_index is not None:
                prediction_start_idx = last_training_index + 1
            else:
                raise ValueError("Cannot determine prediction start: no time column and no last_training_index")
        
        # Get data starting from after training period
        if prediction_start_idx >= len(all_data):
            raise ValueError(
                f"No new data available after training period. "
                f"Training ended at index {last_training_index}, "
                f"but database only has {len(all_data)} records."
            )
        
        # Take data from prediction_start_idx onwards
        prediction_data = all_data.iloc[prediction_start_idx:].copy()
        
        if len(prediction_data) < lookback:
            raise ValueError(
                f"Not enough data for prediction. Need at least {lookback} records "
                f"after training period, but only {len(prediction_data)} available."
            )
        
        return prediction_data, {
            'training_last_timestamp': last_training_timestamp,
            'training_last_index': last_training_index,
            'prediction_start_index': prediction_start_idx,
            'prediction_records': len(prediction_data),
        }
    else:
        # No timestamp info - use all data (backward compatibility)
        return from_database_func(limit=None), None
