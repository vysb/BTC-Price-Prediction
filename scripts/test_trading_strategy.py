"""Test trading strategy on current data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data
from app.predictor import load_models, predict_from_database
from app.evaluator import evaluate_trading_strategy, print_trading_metrics
from app.features import prepare_features
import numpy as np


def main():
    """Test trading strategy."""
    print("=" * 80)
    print("TRADING STRATEGY TEST")
    print("=" * 80)
    
    # Check for models
    model_dir = Path(__file__).parent.parent / "models"
    
    if not model_dir.exists():
        print(f"❌ Model directory not found: {model_dir}")
        print("Please train models first using: python scripts/train_model.py")
        return
    
    # Load models
    print(f"\n📥 Loading models from {model_dir}...")
    try:
        price_model, trend_model = load_models(model_dir)
        print("✅ Models loaded successfully")
    except FileNotFoundError as e:
        print(f"❌ Error loading models: {e}")
        print("Please train models first using: python scripts/train_model.py")
        return
    
    # Load data
    print("\n📥 Loading data from database...")
    df = get_data(limit=5000)  # Use last 5000 records for testing
    
    if len(df) < 100:
        print("❌ Not enough data in database")
        return
    
    # Prepare features
    print("🔧 Preparing features...")
    df_features = prepare_features(df)
    
    # Configuration
    lookback = 30
    forecast_horizons = [1, 24, 168]
    
    # For testing, we'll use a subset of data
    # We need: current prices, future prices, predictions
    test_size = min(1000, len(df_features) - lookback - max(forecast_horizons))
    
    if test_size < 100:
        print("❌ Not enough data for testing")
        return
    
    print(f"\n📊 Testing on {test_size} samples...")
    
    # Get test data
    test_start = len(df_features) - test_size - max(forecast_horizons)
    test_end = len(df_features) - max(forecast_horizons)
    
    df_test = df_features.iloc[test_start:test_end].copy()
    current_prices = df_test['close'].values
    timestamps = df_test['time'].values if 'time' in df_test.columns else None
    
    # For this test, we'll simulate by using actual prices shifted by forecast_horizon
    # In real scenario, you would use model predictions
    print("\n⚠️  Note: This is a simplified test using actual prices.")
    print("    For real trading evaluation, use trained model predictions.")
    
    # Evaluate for each horizon
    for horizon in forecast_horizons:
        print(f"\n{'='*80}")
        print(f"Testing {horizon}h horizon strategy")
        print(f"{'='*80}")
        
        # Get future prices (actual prices at horizon)
        future_start = test_start + horizon
        future_end = test_end + horizon
        
        if future_end <= len(df_features):
            df_future = df_features.iloc[future_start:future_end].copy()
            future_prices = df_future['close'].values[:len(current_prices)]
            
            # For testing, use simple predictions (actual prices with some noise)
            # In production, use model predictions
            predicted_prices = future_prices * (1 + np.random.normal(0, 0.02, len(future_prices)))
            predicted_trends = (predicted_prices > current_prices[:len(predicted_prices)]).astype(float)
            actual_trends = (future_prices > current_prices[:len(future_prices)]).astype(int)
            
            # Save log
            log_dir = model_dir / "trading_logs"
            log_dir.mkdir(exist_ok=True)
            log_path = log_dir / f"test_trading_log_{horizon}h.csv"
            
            # Evaluate trading strategy
            trading_results = evaluate_trading_strategy(
                current_prices=current_prices[:len(future_prices)],
                y_true_prices=future_prices,
                y_pred_prices=predicted_prices,
                y_true_trends=actual_trends,
                y_pred_trends=predicted_trends,
                timestamps=timestamps[:len(future_prices)] if timestamps is not None else None,
                forecast_horizon=horizon,
                min_price_change_pct=1.0,
                min_confidence=0.6,
                initial_capital=1000.0,
                fixed_trade_amount=100.0,
                save_log_path=str(log_path)
            )
            
            # Print metrics
            print_trading_metrics(trading_results, forecast_horizon=horizon)
            
            print(f"\n📝 Detailed log saved to: {log_path}")
            print(f"   To visualize: python scripts/visualize_trading_log.py --log {log_path}")
    
    print("\n" + "=" * 80)
    print("✅ Trading strategy test completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
