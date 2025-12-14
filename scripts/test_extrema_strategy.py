"""Quick test script for extrema-based training strategy."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import init_database, get_data_count
from scripts.train_with_extrema_strategy import train_with_extrema_strategy


def test_extrema_strategy():
    """Test extrema-based training strategy with minimal parameters."""
    print("=" * 70)
    print("Testing Extrema-Based Training Strategy")
    print("=" * 70)
    
    # Initialize database
    init_database()
    
    # Check if we have data
    data_count = get_data_count()
    print(f"\n📊 Database status:")
    print(f"  Total records: {data_count:,}")
    
    if data_count == 0:
        print("\n❌ No data found in database!")
        print("Please load data first:")
        print("  python scripts/load_initial_data.py")
        print("  or")
        print("  python scripts/load_all_data.py")
        return
    
    if data_count < 100:
        print(f"\n⚠️  Warning: Only {data_count} records found.")
        print("For best results, you should have at least 1000+ records.")
    
    print("\n🚀 Starting training with extrema strategy...")
    print("   (Using default parameters for quick test)\n")
    
    try:
        # Run training with optimized parameters
        result = train_with_extrema_strategy(
            model_type="xgboost",
            train_ratio=0.7,
            deviation=0.1,
            random_state=42,  # Fixed seed for reproducibility
            horizon=24,
            volatility_window=30,
            volatility_multiplier=1.5,
            base_threshold=0.01,
            extrema_window=5,
            min_distance=3,
            fees=0.001,
            min_profit_ratio=0.015,  # Balanced threshold
            profit_weight_power=3.0,  # Increased to emphasize profitable examples
            save_path=None,  # Don't save for quick test
            use_feature_selection=True,
            feature_selection_method="combined",
            n_features=None  # Auto-select
        )
        
        print("\n" + "=" * 70)
        print("✅ Test completed successfully!")
        print("=" * 70)
        
        metrics = result["metrics"]
        
        print("\n📈 Key Results (Focus: Buy Match Rate):")
        print(f"  Buy match rate: {metrics['buy_match_rate']:.2%}")
        print(f"  Buy precision: {metrics['buy_precision']:.2%}")
        print(f"  Buy recall: {metrics['buy_recall']:.2%}")
        print(f"  Predicted buy signals: {metrics['predicted_buy_signals']}")
        print(f"  Labeled buy signals: {metrics['labeled_buy_signals']}")
        print(f"  Predicted ROI: {metrics['predicted_roi']:.2f}%")
        
        if metrics['buy_match_rate'] > 0.80:
            print("\n✅ Excellent! Buy match rate > 80%!")
        elif metrics['buy_match_rate'] > 0.60:
            print("\n✅ Good! Buy match rate > 60%")
        elif metrics['buy_match_rate'] > 0.40:
            print("\n⚠️  Buy match rate needs improvement (40-60%)")
        else:
            print("\n❌ Buy match rate is too low (< 40%)")
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    test_extrema_strategy()
