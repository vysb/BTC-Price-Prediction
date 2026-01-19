"""Train models on Modal.com and download to local models/ directory.

Usage:
    modal run scripts/train_modal.py
    # or with custom parameters:
    modal run scripts/train_modal.py --epochs 50 --batch-size 64
"""

import sys
from pathlib import Path
import modal

# Add parent directory to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Modal app
app = modal.App("lunar-model-training")

# Define image with dependencies and local project files
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "sqlalchemy>=2.0.0",
        "scikit-learn>=1.3.0",
        "tensorflow>=2.13.0",
        "h5py",  # Required for saving Keras models
    )
    # Add only the app directory with source code
    .add_local_dir(
        project_root / "app",
        remote_path="/root/app"
    )
)

# Create a volume for storing models (persists between runs)
model_volume = modal.Volume.from_name("lunar-models", create_if_missing=True)


@app.function(
    image=image,
    gpu="T4",  # Use T4 GPU for faster training
    timeout=7200,  # 2 hour timeout for full training
    volumes={"/models": model_volume},
    secrets=[],  # Add any required secrets here
)
def train_models_on_modal(
    df_bytes: bytes,
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 15,
    lookback: int = 60,
    forecast_horizons: list = None,
):
    """Train models on Modal with GPU.
    
    Args:
        df_bytes: Pickled pandas DataFrame
        epochs: Number of training epochs
        batch_size: Batch size for training
        patience: Early stopping patience
        lookback: Lookback window size
        forecast_horizons: List of forecast horizons
        
    Returns:
        Dictionary with training statistics
    """
    import sys
    import pickle
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tensorflow import keras
    import tensorflow as tf
    
    # Add project root to path so we can import app modules
    sys.path.insert(0, "/root")
    
    # Import app modules (they are in /root/app)
    from app.features import prepare_features, prepare_sequences
    from app.trainer import train_models, split_data
    from app.models import create_combined_model
    
    # Configure TensorFlow for GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ Using GPU: {gpus[0].name}")
        except RuntimeError:
            print("⚠️  GPU configuration failed, using CPU")
    
    # Unpickle DataFrame
    df = pickle.loads(df_bytes)
    print(f"\n📊 Loaded {len(df)} records from database")
    
    if forecast_horizons is None:
        forecast_horizons = [1, 24, 168]
    
    # Prepare models directory in volume
    models_dir = Path("/models")
    models_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"\n⚙️  Training Configuration:")
    print(f"  Lookback: {lookback}")
    print(f"  Forecast horizons: {forecast_horizons}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Patience: {patience}")
    
    # Train models using app.trainer
    print("\n🚀 Starting model training...")
    price_model, trend_model, training_info = train_models(
        df=df,
        target_col='close',
        lookback=lookback,
        forecast_horizons=forecast_horizons,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        model_dir=models_dir,
        training_platform="modal"  # Mark as trained on Modal
    )
    
    print("\n✅ Training completed!")
    
    # Ensure models are saved (train_models should have saved them, but double-check)
    price_model_path = models_dir / "price_model_best.h5"
    trend_model_path = models_dir / "trend_model_best.h5"
    
    if not price_model_path.exists():
        price_model_path = models_dir / "price_model_final.h5"
    if not trend_model_path.exists():
        trend_model_path = models_dir / "trend_model_final.h5"
    
    # Save models explicitly to be sure
    if price_model_path.exists():
        print(f"  ✅ Price model saved: {price_model_path}")
    else:
        price_model.save(str(models_dir / "price_model_final.h5"))
        print(f"  ✅ Price model saved explicitly")
    
    if trend_model_path.exists():
        print(f"  ✅ Trend model saved: {trend_model_path}")
    else:
        trend_model.save(str(models_dir / "trend_model_final.h5"))
        print(f"  ✅ Trend model saved explicitly")
    
    # Commit volume changes
    model_volume.commit()
    
    # Return training statistics
    return {
        "status": "success",
        "price_model_loss": training_info['price_history'].get('loss', [])[-1] if training_info['price_history'].get('loss') else None,
        "trend_model_loss": training_info['trend_history'].get('loss', [])[-1] if training_info['trend_history'].get('loss') else None,
        "models_saved": [
            str(p) for p in models_dir.glob("*.h5")
        ]
    }


@app.local_entrypoint()
def main(
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 15,
    lookback: int = 60,
    data_limit: int = None,
):
    """Local entrypoint that trains models on Modal and downloads them.
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size for training
        patience: Early stopping patience
        lookback: Lookback window size
        data_limit: Limit number of records from database (None for all)
    """
    import pickle
    from pathlib import Path
    
    # Load data from local database
    print("=" * 80)
    print("MODAL.COM MODEL TRAINING")
    print("=" * 80)
    print("\n📥 Loading data from local database...")
    
    from app.database import get_data, get_data_count
    
    data_count = get_data_count()
    print(f"📊 Database contains {data_count:,} records")
    
    if data_count < 1000:
        print("❌ Not enough data in database (minimum 1000 records required)")
        return
    
    # Load data
    df = get_data(limit=data_limit)
    print(f"✅ Loaded {len(df)} records")
    
    if 'close' not in df.columns:
        print("❌ Data must contain 'close' column")
        return
    
    # Serialize DataFrame
    print("\n📦 Serializing data...")
    df_bytes = pickle.dumps(df)
    print(f"✅ Data serialized: {len(df_bytes) / 1024 / 1024:.2f} MB")
    
    # Train on Modal
    print("\n🚀 Starting training on Modal.com...")
    print(f"\n⚙️  Configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Patience: {patience}")
    print(f"  Lookback: {lookback}")
    print(f"  GPU: T4 (NVIDIA)")
    
    try:
        # Call Modal function
        result = train_models_on_modal.remote(
            df_bytes=df_bytes,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            lookback=lookback,
            forecast_horizons=[1, 24, 168],
        )
        
        print(f"\n✅ Training completed on Modal")
        print(f"📊 Results:")
        print(f"  Price model final loss: {result.get('price_model_loss', 'N/A')}")
        print(f"  Trend model final loss: {result.get('trend_model_loss', 'N/A')}")
        print(f"  Models saved: {len(result.get('models_saved', []))} files")
        
    except Exception as e:
        print(f"\n❌ Error during training on Modal: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Download models from volume to local directory
    print("\n📥 Downloading models from Modal volume to local directory...")
    local_models_dir = project_root / "models"
    local_models_dir.mkdir(exist_ok=True, parents=True)
    
    # List and download files from volume
    with model_volume.mount() as mount_path:
        models_path = Path(mount_path) / "models"
        
        if not models_path.exists():
            print("  ⚠️  Models directory not found in volume")
            return
        
        model_files = list(models_path.glob("*.h5"))
        metadata_file = models_path / "model_metadata.json"
        
        if not model_files:
            print("  ⚠️  No model files (.h5) found in volume")
            return
        
        print(f"  📦 Found {len(model_files)} model file(s)")
        
        import shutil
        for model_file in model_files:
            dest_path = local_models_dir / model_file.name
            shutil.copy(model_file, dest_path)
            file_size_mb = model_file.stat().st_size / 1024 / 1024
            print(f"  ✅ Downloaded {model_file.name} ({file_size_mb:.2f} MB)")
        
        # Download metadata file
        metadata_file = models_path / "model_metadata.json"
        if metadata_file.exists():
            dest_metadata = local_models_dir / "model_metadata.json"
            shutil.copy(metadata_file, dest_metadata)
            print(f"  ✅ Downloaded model_metadata.json")
        else:
            print(f"  ⚠️  model_metadata.json not found in volume")
    
    print(f"\n{'='*80}")
    print(f"✅ All models downloaded successfully!")
    print(f"📁 Models location: {local_models_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    # This file is run with: modal run scripts/train_modal.py
    pass
