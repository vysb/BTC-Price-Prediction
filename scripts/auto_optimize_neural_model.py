"""Automatic hyperparameter optimization for neural network model."""

import sys
import argparse
from pathlib import Path
from typing import Dict, Optional
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("⚠️  Optuna not available. Install with: pip install optuna")

from scripts.train_neural_model import train_neural_model
from scripts.auto_test_neural_model import auto_test_neural_model
from app.training.metrics import calculate_composite_metric
from app.utils import parse_date_to_timestamp, format_timestamp


def objective(
    trial,
    cutoff_time: int,
    target_improvement: float = 0.20,
    n_jobs: int = 1,
    output_dir: str = "results"
) -> float:
    """Optuna objective function for hyperparameter optimization.
    
    Args:
        trial: Optuna trial object
        cutoff_time: Cutoff timestamp for training
        target_improvement: Target improvement over baseline
        n_jobs: Number of parallel jobs
        output_dir: Output directory
        
    Returns:
        Composite metric score (higher is better)
    """
    # Suggest hyperparameters
    sequence_length = trial.suggest_categorical("sequence_length", [12, 24, 36, 48])
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128, 256])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
    dropout = trial.suggest_categorical("dropout", [0.1, 0.2, 0.3, 0.4])
    learning_rate = trial.suggest_categorical("learning_rate", [1e-5, 1e-4, 1e-3])
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    
    # Create temporary model path
    model_path = Path(output_dir) / f"temp_model_{trial.number}.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Train model
        print(f"\nTrial {trial.number}: Training model...")
        print(f"  sequence_length={sequence_length}, hidden_dim={hidden_dim}, "
              f"num_layers={num_layers}, n_heads={n_heads}, dropout={dropout}, "
              f"learning_rate={learning_rate}, batch_size={batch_size}")
        
        train_neural_model(
            cutoff_time=cutoff_time,
            sequence_length=sequence_length,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            n_heads=n_heads,
            dropout=dropout,
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=30,  # Fewer epochs for optimization
            save_path=str(model_path)
        )
        
        # Test model
        print(f"Trial {trial.number}: Testing model...")
        test_results = auto_test_neural_model(
            model_path=str(model_path),
            cutoff_time=cutoff_time,
            output_dir=output_dir
        )
        
        # Get composite metric
        model_metrics = test_results.get("metrics", {})
        composite = calculate_composite_metric(
            direction_accuracy=model_metrics.get("direction_accuracy", 0.0),
            trend_hit_rate=model_metrics.get("trend_hit_rate", 0.0),
            profitable_trade_ratio=model_metrics.get("profitable_trade_ratio", 0.0),
            expected_return_per_trade=model_metrics.get("expected_return_per_trade", 0.0)
        )
        
        # Check if target improvement is met
        comparison = test_results.get("comparison", {})
        overall_improvement = comparison.get("overall_improvement", 0.0)
        
        # Store trial metrics
        trial.set_user_attr("direction_accuracy", model_metrics.get("direction_accuracy", 0.0))
        trial.set_user_attr("trend_hit_rate", model_metrics.get("trend_hit_rate", 0.0))
        trial.set_user_attr("profitable_trade_ratio", model_metrics.get("profitable_trade_ratio", 0.0))
        trial.set_user_attr("overall_improvement", overall_improvement)
        trial.set_user_attr("target_met", overall_improvement >= target_improvement)
        
        print(f"Trial {trial.number}: Composite metric = {composite:.4f}, "
              f"Improvement = {overall_improvement*100:.2f}%")
        
        # Clean up temporary model
        if model_path.exists():
            model_path.unlink()
        
        return composite
        
    except Exception as e:
        print(f"❌ Trial {trial.number} failed: {e}")
        # Clean up on error
        if model_path.exists():
            model_path.unlink()
        raise optuna.TrialPruned()
    
    finally:
        # Clean up metadata file if exists
        metadata_path = model_path.with_suffix(".json")
        if metadata_path.exists():
            metadata_path.unlink()


def auto_optimize_neural_model(
    cutoff_time: int,
    n_trials: int = 50,
    target_improvement: float = 0.20,
    output_dir: str = "results",
    study_name: Optional[str] = None,
    n_jobs: int = 1
) -> Dict:
    """Automatically optimize hyperparameters for neural network model.
    
    Args:
        cutoff_time: Cutoff timestamp for training data
        n_trials: Number of optimization trials
        target_improvement: Target improvement over baseline (0.20 = 20%)
        output_dir: Output directory for results
        study_name: Name for Optuna study
        n_jobs: Number of parallel jobs
        
    Returns:
        Dictionary with optimization results
    """
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna is required for optimization. Install with: pip install optuna")
    
    print("="*60)
    print("AUTOMATIC HYPERPARAMETER OPTIMIZATION")
    print("="*60)
    print(f"Cutoff time: {format_timestamp(cutoff_time)}")
    print(f"Number of trials: {n_trials}")
    print(f"Target improvement: {target_improvement*100:.1f}%")
    print(f"Output directory: {output_dir}")
    print("="*60 + "\n")
    
    # Create study
    if study_name is None:
        study_name = f"neural_model_opt_{cutoff_time}"
    
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    
    # Run optimization
    print("Starting optimization...")
    study.optimize(
        lambda trial: objective(trial, cutoff_time, target_improvement, n_jobs, output_dir),
        n_trials=n_trials,
        n_jobs=n_jobs,
        show_progress_bar=True
    )
    
    # Get best trial
    best_trial = study.best_trial
    best_params = best_trial.params
    best_value = best_trial.value
    
    print("\n" + "="*60)
    print("OPTIMIZATION RESULTS")
    print("="*60)
    print(f"Best composite metric: {best_value:.4f}")
    print(f"Best parameters:")
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    best_attrs = best_trial.user_attrs
    print(f"\nBest trial metrics:")
    print(f"  Direction Accuracy: {best_attrs.get('direction_accuracy', 0.0):.4f}")
    print(f"  Trend Hit Rate: {best_attrs.get('trend_hit_rate', 0.0):.4f}")
    print(f"  Profitable Trade Ratio: {best_attrs.get('profitable_trade_ratio', 0.0):.4f}")
    print(f"  Overall Improvement: {best_attrs.get('overall_improvement', 0.0)*100:.2f}%")
    print(f"  Target Met: {'✅' if best_attrs.get('target_met', False) else '❌'}")
    print("="*60)
    
    # Save study
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    study_path = output_path / f"optimization_study_{cutoff_time}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    optuna.storages.JsonFileStorage(str(study_path))
    
    # Compile results
    results = {
        "best_params": best_params,
        "best_value": best_value,
        "best_trial_attrs": best_attrs,
        "target_improvement": target_improvement,
        "target_met": best_attrs.get("target_met", False),
        "n_trials": n_trials,
        "study_name": study_name,
        "timestamp": datetime.now().isoformat()
    }
    
    results_path = output_path / f"optimization_results_{cutoff_time}.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automatically optimize neural network model")
    parser.add_argument(
        "--cutoff-time",
        type=str,
        required=True,
        help="Cutoff date for training data"
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
        help="Number of optimization trials"
    )
    parser.add_argument(
        "--target-improvement",
        type=float,
        default=0.20,
        help="Target improvement over baseline (e.g., 0.20 = 20%)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory"
    )
    parser.add_argument(
        "--study-name",
        type=str,
        help="Name for Optuna study"
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of parallel jobs"
    )
    
    args = parser.parse_args()
    
    # Parse cutoff time
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    
    auto_optimize_neural_model(
        cutoff_time=cutoff_timestamp,
        n_trials=args.n_trials,
        target_improvement=args.target_improvement,
        output_dir=args.output_dir,
        study_name=args.study_name,
        n_jobs=args.n_jobs
    )
