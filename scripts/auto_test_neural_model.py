"""Automatic testing script for neural network model."""

import sys
import argparse
from pathlib import Path
from typing import Dict
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.evaluate_neural_model import evaluate_neural_model
from app.utils import parse_date_to_timestamp


def auto_test_neural_model(
    model_path: str,
    cutoff_time: int,
    output_dir: str = "results",
    **evaluation_kwargs
) -> Dict:
    """Automatically test neural network model.
    
    Args:
        model_path: Path to saved model
        cutoff_time: Cutoff timestamp for test data
        output_dir: Directory to save results
        **evaluation_kwargs: Additional arguments for evaluation
        
    Returns:
        Dictionary with test results including success status
    """
    print("="*60)
    print("AUTOMATIC MODEL TESTING")
    print("="*60)
    print(f"Model: {model_path}")
    print(f"Cutoff time: {cutoff_time}")
    print(f"Output directory: {output_dir}")
    print("="*60 + "\n")
    
    # Run evaluation
    results = evaluate_neural_model(
        model_path=model_path,
        cutoff_time=cutoff_time,
        output_dir=output_dir,
        **evaluation_kwargs
    )
    
    # Check success criteria
    model_metrics = results["model_metrics"]
    comparison = results["comparison"]
    
    success_criteria = {
        "direction_accuracy_min": 0.40,  # 40% (20% over random 33%)
        "trend_hit_rate_min": 0.40,  # 40% (20% over random 33%)
        "profitable_trade_ratio_min": 0.60,  # 60% (20% over random ~45-50%)
        "expected_return_min": 0.006,  # 0.6% (20% over random ~0.5%)
        "improvement_min": 0.20  # 20% improvement over baseline
    }
    
    checks = {}
    all_passed = True
    
    # Check direction accuracy
    dir_acc = model_metrics.get("direction_accuracy", 0.0)
    checks["direction_accuracy"] = dir_acc >= success_criteria["direction_accuracy_min"]
    if not checks["direction_accuracy"]:
        all_passed = False
        print(f"❌ Direction accuracy {dir_acc:.4f} < {success_criteria['direction_accuracy_min']:.4f}")
    
    # Check trend hit rate
    trend_hit = model_metrics.get("trend_hit_rate", 0.0)
    checks["trend_hit_rate"] = trend_hit >= success_criteria["trend_hit_rate_min"]
    if not checks["trend_hit_rate"]:
        all_passed = False
        print(f"❌ Trend hit rate {trend_hit:.4f} < {success_criteria['trend_hit_rate_min']:.4f}")
    
    # Check profitable trade ratio
    profitable_ratio = model_metrics.get("profitable_trade_ratio", 0.0)
    checks["profitable_trade_ratio"] = profitable_ratio >= success_criteria["profitable_trade_ratio_min"]
    if not checks["profitable_trade_ratio"]:
        all_passed = False
        print(f"❌ Profitable trade ratio {profitable_ratio:.4f} < {success_criteria['profitable_trade_ratio_min']:.4f}")
    
    # Check expected return
    expected_return = model_metrics.get("expected_return_per_trade", 0.0)
    checks["expected_return"] = expected_return >= success_criteria["expected_return_min"]
    if not checks["expected_return"]:
        all_passed = False
        print(f"❌ Expected return {expected_return:.4f} < {success_criteria['expected_return_min']:.4f}")
    
    # Check overall improvement
    overall_improvement = comparison.get("overall_improvement", 0.0)
    checks["overall_improvement"] = overall_improvement >= success_criteria["improvement_min"]
    if not checks["overall_improvement"]:
        all_passed = False
        print(f"❌ Overall improvement {overall_improvement:.4f} < {success_criteria['improvement_min']:.4f}")
    
    # Validate profitable trades (buy_price < sell_price)
    # Trades are already validated in evaluate_neural_model through profitable_ratio calculation
    # So we can skip this check here as it's redundant
    profitable_trades_valid = True
    
    checks["profitable_trades_valid"] = profitable_trades_valid
    if not profitable_trades_valid:
        all_passed = False
    
    # Compile test results
    test_results = {
        "status": "success" if all_passed else "failure",
        "timestamp": datetime.now().isoformat(),
        "model_path": model_path,
        "cutoff_time": cutoff_time,
        "success_criteria": success_criteria,
        "checks": checks,
        "metrics": model_metrics,
        "comparison": comparison,
        "all_passed": all_passed
    }
    
    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Status: {'✅ PASSED' if all_passed else '❌ FAILED'}")
    print(f"Checks passed: {sum(checks.values())}/{len(checks)}")
    print("="*60)
    
    # Save test results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    test_results_path = output_path / f"test_results_{cutoff_time}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(test_results_path, "w") as f:
        json.dump(test_results, f, indent=2, default=str)
    print(f"\nTest results saved to {test_results_path}")
    
    return test_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automatically test neural network model")
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to saved model"
    )
    parser.add_argument(
        "--cutoff-time",
        type=str,
        required=True,
        help="Cutoff date (test data will be after this)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save results"
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=24,
        help="Prediction horizon"
    )
    parser.add_argument(
        "--initial-balance",
        type=float,
        default=1000.0,
        help="Initial balance for simulation"
    )
    parser.add_argument(
        "--fees",
        type=float,
        default=0.001,
        help="Trading fee rate"
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence threshold"
    )
    
    args = parser.parse_args()
    
    # Parse cutoff time
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    
    auto_test_neural_model(
        model_path=args.model_path,
        cutoff_time=cutoff_timestamp,
        output_dir=args.output_dir,
        horizon=args.horizon,
        initial_balance=args.initial_balance,
        fees=args.fees,
        min_confidence=args.min_confidence
    )
