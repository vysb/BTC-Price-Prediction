"""Quick test to verify model creation and data preparation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data
from app.features import prepare_features, prepare_sequences
from app.models import create_combined_model
import numpy as np


def main():
    """Quick test of model creation and data preparation."""
    print("=" * 80)
    print("QUICK TEST - Model Creation & Data Preparation")
    print("=" * 80)
    
    # Load small sample of data
    print("\n📥 Loading data sample...")
    df = get_data(limit=500)
    print(f"Loaded {len(df)} records")
    
    if 'close' not in df.columns:
        print("❌ No 'close' column found")
        return
    
    # Prepare features
    print("\n🔧 Preparing features...")
    try:
        df_features = prepare_features(df)
        print(f"✅ Features prepared: {len(df_features.columns)} columns")
        print(f"   Sample columns: {list(df_features.columns[:5])}")
    except Exception as e:
        print(f"❌ Error preparing features: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Prepare sequences
    print("\n📊 Preparing sequences...")
    try:
        lookback = 60
        forecast_horizons = [1, 24, 168]
        
        X, y_price, y_trend = prepare_sequences(
            df_features,
            target_col='close',
            lookback=lookback,
            forecast_horizons=forecast_horizons
        )
        
        print(f"✅ Sequences prepared:")
        print(f"   X shape: {X.shape}")
        print(f"   y_price shape: {y_price.shape}")
        print(f"   y_trend shape: {y_trend.shape}")
        print(f"   Number of sequences: {len(X)}")
        
    except Exception as e:
        print(f"❌ Error preparing sequences: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Create models
    print("\n🏗️  Creating models...")
    try:
        input_shape = (X.shape[1], X.shape[2])
        price_model, trend_model = create_combined_model(
            input_shape=input_shape,
            forecast_horizons=forecast_horizons
        )
        
        print(f"✅ Models created:")
        print(f"   Price model inputs: {price_model.input_shape}")
        print(f"   Price model outputs: {len(price_model.outputs)}")
        print(f"   Trend model inputs: {trend_model.input_shape}")
        print(f"   Trend model outputs: {len(trend_model.outputs)}")
        
        # Test prediction
        print("\n🔮 Testing prediction...")
        test_X = X[:1]  # Single sample
        
        # Predictions don't need targets - just test forward pass
        price_pred = price_model.predict(test_X, verbose=0)
        trend_pred = trend_model.predict(test_X, verbose=0)
        
        print(f"✅ Predictions successful:")
        print(f"   Price predictions: {len(price_pred)} outputs")
        print(f"   Trend predictions: {len(trend_pred)} outputs")
        
        # Test training step (single batch)
        print("\n🎯 Testing training step (single batch)...")
        try:
            # Use a very small subset
            train_X = X[:10]
            # Use LISTS instead of dicts - TensorFlow matches by position
            train_y_price = [y_price[:10, i] for i in range(len(forecast_horizons))]
            train_y_trend = [y_trend[:10, i] for i in range(len(forecast_horizons))]
            
            # Train for 1 epoch with 1 batch
            price_model.fit(
                train_X,
                train_y_price,  # Use list
                epochs=1,
                batch_size=10,
                verbose=0
            )
            
            trend_model.fit(
                train_X,
                train_y_trend,  # Use list
                epochs=1,
                batch_size=10,
                verbose=0
            )
            
            print("✅ Training step successful!")
            
        except Exception as e:
            print(f"❌ Error in training step: {e}")
            import traceback
            traceback.print_exc()
            return
        
    except Exception as e:
        print(f"❌ Error creating models: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 80)
    print("✅ ALL TESTS PASSED!")
    print("=" * 80)
    print("\nThe system is ready for full training.")
    print("You can now run: python scripts/train_model.py")


if __name__ == "__main__":
    main()
