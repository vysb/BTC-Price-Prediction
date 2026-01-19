"""Script to test BTC predictions on current data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, get_data_count
from app.predictor import load_models, predict_from_database
from app.utils import format_timestamp
from app.model_metadata import load_model_metadata, validate_metadata


def format_price(price: float) -> str:
    """Format price for display."""
    return f"${price:,.2f}"


def format_change(change: float, change_pct: float) -> str:
    """Format price change for display."""
    sign = "+" if change >= 0 else ""
    return f"{sign}{format_price(change)} ({sign}{change_pct:.2f}%)"


def print_predictions(results: dict, forecast_horizons: list = [1, 24, 168]) -> None:
    """Print predictions in a formatted way.
    
    Args:
        results: Prediction results dictionary
        forecast_horizons: List of forecast horizons
    """
    print("\n" + "=" * 80)
    print("BTC PRICE PREDICTIONS")
    print("=" * 80)
    
    current_price = results['current_price']
    print(f"\n💰 Current Price: {format_price(current_price)}")
    
    print("\n📊 Predictions:")
    print("-" * 80)
    print(
        f"{'Horizon':<15} {'Predicted Price':<20} {'Change':<25} "
        f"{'Trend':<10} {'Confidence':<15}"
    )
    print("-" * 80)
    
    for horizon in forecast_horizons:
        key = f'{horizon}h'
        if key in results['predictions']:
            pred = results['predictions'][key]
            
            horizon_label = f"{horizon}h"
            if horizon == 1:
                horizon_label = "1 hour"
            elif horizon == 24:
                horizon_label = "1 day"
            elif horizon == 168:
                horizon_label = "1 week"
            
            predicted_price = pred['price']
            change = pred['price_change']
            change_pct = pred['price_change_pct']
            trend = pred['trend']
            confidence = pred['trend_probability'] * 100
            
            trend_emoji = "📈" if trend == 'up' else "📉"
            
            print(
                f"{horizon_label:<15} "
                f"{format_price(predicted_price):<20} "
                f"{format_change(change, change_pct):<25} "
                f"{trend_emoji} {trend:<8} "
                f"{confidence:.1f}%"
            )
    
    print("\n" + "=" * 80)


def main():
    """Test predictions on current data."""
    print("=" * 80)
    print("BTC PREDICTION TESTING")
    print("=" * 80)
    
    # Check database
    data_count = get_data_count()
    print(f"\n📊 Database contains {data_count:,} records")
    
    if data_count == 0:
        print("❌ Database is empty. Please load data first.")
        return
    
    # Check for models
    model_dir = Path(__file__).parent.parent / "models"
    
    if not model_dir.exists():
        print(f"❌ Model directory not found: {model_dir}")
        print("\n💡 Please train models first using one of:")
        print("   - Local training: python scripts/train_model.py")
        print("   - Cloud training (GPU): modal run scripts/train_modal.py")
        return
    
    # Check if models exist
    price_model_files = list(model_dir.glob("price_model*.h5"))
    trend_model_files = list(model_dir.glob("trend_model*.h5"))
    
    if not price_model_files or not trend_model_files:
        print(f"❌ Model files not found in {model_dir}")
        print(f"   Found price models: {[f.name for f in price_model_files]}")
        print(f"   Found trend models: {[f.name for f in trend_model_files]}")
        print("\n💡 Please train models first using one of:")
        print("   - Local training: python scripts/train_model.py")
        print("   - Cloud training (GPU): modal run scripts/train_modal.py")
        return
    
    # Load models
    print(f"\n📥 Loading models from {model_dir}...")
    try:
        price_model, trend_model = load_models(model_dir)
        print("✅ Models loaded successfully")
        # Show which model files were loaded
        price_file = price_model_files[0].name if price_model_files else "N/A"
        trend_file = trend_model_files[0].name if trend_model_files else "N/A"
        print(f"   Price model: {price_file}")
        print(f"   Trend model: {trend_file}")
    except FileNotFoundError as e:
        print(f"❌ Error loading models: {e}")
        print("\n💡 Please train models first using one of:")
        print("   - Local training: python scripts/train_model.py")
        print("   - Cloud training (GPU): modal run scripts/train_modal.py")
        return
    
    # Load metadata and validate
    print(f"\n📋 Loading model metadata...")
    metadata = load_model_metadata(model_dir)
    
    if metadata:
        is_valid, error_msg = validate_metadata(model_dir)
        if not is_valid:
            print(f"⚠️  {error_msg}")
            print("   Continuing anyway, but predictions may use training data.")
        else:
            training_config = metadata.get('training_config', {})
            data_info = metadata.get('data_info', {})
            lookback = training_config.get('lookback', 60)
            forecast_horizons = training_config.get('forecast_horizons', [1, 24, 168])
            training_platform = metadata.get('training_platform', 'unknown')
            
            print(f"✅ Metadata loaded:")
            print(f"   Training platform: {training_platform}")
            print(f"   Lookback: {lookback}")
            print(f"   Forecast horizons: {forecast_horizons}")
            print(f"   Training ended at record: {data_info.get('last_record_index', 'N/A')}")
            if data_info.get('last_timestamp'):
                from app.utils import format_timestamp
                print(f"   Training last timestamp: {format_timestamp(data_info.get('last_timestamp'))}")
            print(f"   Total training records: {data_info.get('record_count', 'N/A')}")
    else:
        lookback = 60
        forecast_horizons = [1, 24, 168]
        print(f"⚠️  No metadata found - using default values")
        print(f"   Lookback: {lookback}, Forecast horizons: {forecast_horizons}")
    
    # Get latest data info
    total_records = get_data_count()
    df_sample = get_data(limit=1)
    
    if len(df_sample) > 0 and 'time' in df_sample.columns:
        latest_time = df_sample['time'].iloc[-1]
        print(f"\n📅 Latest data timestamp in database: {format_timestamp(latest_time)}")
        print(f"📊 Total records in database: {total_records:,}")
    
    # Make predictions
    print(f"\n🔮 Making predictions...")
    if metadata:
        print(f"  Using last {lookback} records from data AFTER training period")
    else:
        print(f"  Using last {lookback} records from database")
    print(f"  Forecasting: {forecast_horizons} hours ahead (1h, 1d, 1w)")
    
    try:
        results = predict_from_database(
            price_model=price_model,
            trend_model=trend_model,
            model_dir=model_dir,  # Pass model_dir to use metadata
            lookback=None,  # Will use from metadata if available
            forecast_horizons=forecast_horizons,
            limit=None  # Ignored if metadata exists
        )
        
        # Print results
        print_predictions(results, forecast_horizons)
        
        # Additional info
        print("\n💡 Interpretation:")
        print("  - Predicted Price: Expected BTC price at the given horizon")
        print("  - Change: Predicted price change from current price")
        print("  - Trend: Expected direction (up/down)")
        print("  - Confidence: Model confidence in trend prediction (0-100%)")
        
    except ValueError as e:
        print(f"\n❌ Error: {e}")
        print(f"Need at least {lookback} records in database for predictions")
    except Exception as e:
        print(f"\n❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
