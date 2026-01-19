"""Script to train BTC prediction models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, get_data_count
from app.trainer import train_models
from app.evaluator import (
    evaluate_price_predictions,
    evaluate_trend_predictions,
    print_evaluation_results,
    plot_price_predictions,
    plot_trend_predictions
)
from tensorflow import keras
import numpy as np


def main():
    """Train models and evaluate performance."""
    print("=" * 80)
    print("BTC PREDICTION MODEL TRAINING")
    print("=" * 80)
    
    # Check database
    data_count = get_data_count()
    print(f"\n📊 Database contains {data_count:,} records")
    
    if data_count < 1000:
        print("⚠️  Warning: Limited data available. Model performance may be poor.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Load data
    print("\n📥 Loading data from database...")
    df = get_data()
    print(f"Loaded {len(df)} records")
    
    if 'close' not in df.columns:
        raise ValueError("Data must contain 'close' column")
    
    # Configuration
    lookback = 60
    forecast_horizons = [1, 24, 168]  # 1h, 1d, 1w
    epochs = 100
    batch_size = 32
    patience = 15
    
    # Model directory
    model_dir = Path(__file__).parent.parent / "models"
    model_dir.mkdir(exist_ok=True)
    
    print(f"\n⚙️  Configuration:")
    print(f"  Lookback window: {lookback} hours")
    print(f"  Forecast horizons: {forecast_horizons} hours (1h, 1d, 1w)")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Early stopping patience: {patience}")
    print(f"  Model directory: {model_dir}")
    
    # Train models
    print("\n🚀 Starting model training...")
    try:
        price_model, trend_model, training_info = train_models(
            df=df,
            target_col='close',
            lookback=lookback,
            forecast_horizons=forecast_horizons,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            model_dir=model_dir
        )
        
        print("\n✅ Model training completed!")
        
        # Evaluate on test set
        print("\n📈 Evaluating models on test set...")
        test_data = training_info['test_data']
        X_test = test_data['X_test']
        y_price_test = test_data['y_price_test']
        y_trend_test = test_data['y_trend_test']
        
        # Prepare targets for multi-output
        y_price_test_list = [y_price_test[:, i] for i in range(len(forecast_horizons))]
        y_trend_test_list = [y_trend_test[:, i] for i in range(len(forecast_horizons))]
        
        # Predictions
        price_predictions = price_model.predict(X_test, verbose=0)
        trend_predictions = trend_model.predict(X_test, verbose=0)
        
        # Convert to numpy arrays
        y_price_pred = np.column_stack([pred.flatten() for pred in price_predictions])
        y_trend_pred = np.column_stack([pred.flatten() for pred in trend_predictions])
        
        # Evaluate
        price_metrics = evaluate_price_predictions(
            y_price_test, y_price_pred, forecast_horizons
        )
        trend_metrics = evaluate_trend_predictions(
            y_trend_test, y_trend_pred, forecast_horizons
        )
        
        # Print results
        print_evaluation_results(price_metrics, trend_metrics, forecast_horizons)
        
        # Save plots
        plots_dir = model_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        plot_price_predictions(
            y_price_test, y_price_pred, forecast_horizons,
            save_path=str(plots_dir / "price_predictions.png")
        )
        plot_trend_predictions(
            y_trend_test, y_trend_pred, forecast_horizons,
            save_path=str(plots_dir / "trend_predictions.png")
        )
        
        print(f"\n📊 Plots saved to {plots_dir}")
        print(f"✅ Models saved to {model_dir}")
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
