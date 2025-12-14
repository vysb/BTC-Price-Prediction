"""Automatic prototype runner - full cycle without confirmations."""

import sys
import argparse
from pathlib import Path
from typing import Optional, Dict
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import init_database
from scripts.update_data import update_data_from_lunarcrush
from scripts.train_neural_model import train_neural_model
from scripts.auto_test_neural_model import auto_test_neural_model
from scripts.auto_optimize_neural_model import auto_optimize_neural_model
from app.utils import parse_date_to_timestamp, format_timestamp
import os


def run_prototype(
    cutoff_time: int,
    update_data: bool = False,
    skip_optimization: bool = False,
    iterative: bool = False,
    max_iterations: int = 1,
    target_improvement: float = 0.20,
    output_dir: str = "results",
    model_params: Optional[Dict] = None,
    optimization_params: Optional[Dict] = None
) -> Dict:
    """Run full prototype cycle without confirmations.
    
    Args:
        cutoff_time: Cutoff timestamp for train/test split
        update_data: Whether to update data before training
        skip_optimization: Skip automatic optimization step
        iterative: Run in iterative mode (multiple cycles)
        max_iterations: Maximum number of iterations
        target_improvement: Target improvement over baseline
        output_dir: Output directory for results
        model_params: Optional model parameters for initial training
        optimization_params: Optional optimization parameters
        
    Returns:
        Dictionary with final results
    """
    print("="*60)
    print("PROTOTYPE RUNNER - FULL CYCLE")
    print("="*60)
    print(f"Cutoff time: {format_timestamp(cutoff_time)}")
    print(f"Update data: {update_data}")
    print(f"Skip optimization: {skip_optimization}")
    print(f"Iterative mode: {iterative}")
    print(f"Max iterations: {max_iterations}")
    print(f"Target improvement: {target_improvement*100:.1f}%")
    print(f"Output directory: {output_dir}")
    print("="*60 + "\n")
    
    # Initialize database
    init_database()
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        print(f"\n{'='*60}")
        print(f"ITERATION {iteration}/{max_iterations}")
        print(f"{'='*60}\n")
        
        iteration_results = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "cutoff_time": cutoff_time
        }
        
        # Step 1: Update data (if requested)
        if update_data:
            print("Step 1: Updating data...")
            try:
                api_key = os.getenv("LUNARCRUSH_API_KEY")
                if not api_key:
                    print("⚠️  LUNARCRUSH_API_KEY not set, skipping data update")
                else:
                    success = update_data_from_lunarcrush(api_key=api_key)
                    iteration_results["data_update"] = {"success": success}
                    if success:
                        print("✅ Data updated successfully")
                    else:
                        print("❌ Data update failed")
            except Exception as e:
                print(f"❌ Error updating data: {e}")
                iteration_results["data_update"] = {"success": False, "error": str(e)}
        
        # Step 2: Train initial model
        print("\nStep 2: Training initial model...")
        
        # Default model parameters
        if model_params is None:
            model_params = {
                "sequence_length": 24,
                "hidden_dim": 128,
                "num_layers": 2,
                "n_heads": 8,
                "dropout": 0.2,
                "learning_rate": 1e-4,
                "batch_size": 32,
                "epochs": 50
            }
        
        model_path = output_path / f"model_iteration_{iteration}_{cutoff_time}.pkl"
        
        try:
            train_neural_model(
                cutoff_time=cutoff_time,
                save_path=str(model_path),
                **model_params
            )
            iteration_results["initial_training"] = {"success": True, "model_path": str(model_path)}
            print(f"✅ Model trained and saved to {model_path}")
        except Exception as e:
            print(f"❌ Error training model: {e}")
            iteration_results["initial_training"] = {"success": False, "error": str(e)}
            if not iterative:
                break
            continue
        
        # Step 3: Automatic testing
        print("\nStep 3: Automatic testing...")
        try:
            test_results = auto_test_neural_model(
                model_path=str(model_path),
                cutoff_time=cutoff_time,
                output_dir=str(output_path)
            )
            iteration_results["initial_test"] = test_results
            print(f"✅ Initial test completed: {test_results['status']}")
        except Exception as e:
            print(f"❌ Error in initial testing: {e}")
            iteration_results["initial_test"] = {"success": False, "error": str(e)}
            if not iterative:
                break
            continue
        
        # Step 4: Automatic optimization (if needed and not skipped)
        if not skip_optimization and not test_results.get("all_passed", False):
            print("\nStep 4: Automatic optimization (targets not met)...")
            
            # Default optimization parameters
            if optimization_params is None:
                optimization_params = {
                    "n_trials": 30,
                    "target_improvement": target_improvement,
                    "n_jobs": 1
                }
            
            try:
                opt_results = auto_optimize_neural_model(
                    cutoff_time=cutoff_time,
                    output_dir=str(output_path),
                    **optimization_params
                )
                iteration_results["optimization"] = opt_results
                
                # Retrain with best parameters
                if opt_results.get("target_met", False):
                    print("\nRetraining with best parameters...")
                    best_params = opt_results["best_params"]
                    
                    # Update model params with best parameters
                    model_params.update({
                        "sequence_length": best_params.get("sequence_length", 24),
                        "hidden_dim": best_params.get("hidden_dim", 128),
                        "num_layers": best_params.get("num_layers", 2),
                        "n_heads": best_params.get("n_heads", 8),
                        "dropout": best_params.get("dropout", 0.2),
                        "learning_rate": best_params.get("learning_rate", 1e-4),
                        "batch_size": best_params.get("batch_size", 32)
                    })
                    
                    # Retrain with best params
                    best_model_path = output_path / f"best_model_iteration_{iteration}_{cutoff_time}.pkl"
                    train_neural_model(
                        cutoff_time=cutoff_time,
                        save_path=str(best_model_path),
                        **model_params
                    )
                    
                    # Test optimized model
                    print("Testing optimized model...")
                    final_test_results = auto_test_neural_model(
                        model_path=str(best_model_path),
                        cutoff_time=cutoff_time,
                        output_dir=str(output_path)
                    )
                    iteration_results["final_test"] = final_test_results
                    iteration_results["best_model_path"] = str(best_model_path)
                    
                    print(f"✅ Optimization completed: Target {'met' if final_test_results.get('all_passed') else 'not met'}")
                else:
                    print("⚠️  Optimization did not meet target, using initial model")
                
            except Exception as e:
                print(f"❌ Error in optimization: {e}")
                iteration_results["optimization"] = {"success": False, "error": str(e)}
        else:
            if skip_optimization:
                print("\nStep 4: Skipped (--skip-optimization flag)")
            else:
                print("\nStep 4: Skipped (targets already met)")
            iteration_results["optimization"] = {"skipped": True}
        
        # Step 5: Final evaluation
        print("\nStep 5: Final evaluation...")
        
        # Use best model if available, otherwise use initial model
        final_model_path = iteration_results.get("best_model_path", str(model_path))
        
        try:
            from scripts.evaluate_neural_model import evaluate_neural_model
            final_eval = evaluate_neural_model(
                model_path=final_model_path,
                cutoff_time=cutoff_time,
                output_dir=str(output_path)
            )
            iteration_results["final_evaluation"] = final_eval
            print("✅ Final evaluation completed")
        except Exception as e:
            print(f"❌ Error in final evaluation: {e}")
            iteration_results["final_evaluation"] = {"success": False, "error": str(e)}
        
        all_results.append(iteration_results)
        
        # Save iteration results
        iteration_file = output_path / f"iteration_{iteration}_results_{cutoff_time}.json"
        with open(iteration_file, "w") as f:
            json.dump(iteration_results, f, indent=2, default=str)
        
        # Check if we should continue
        if not iterative:
            break
        
        # If targets met, we can stop early
        if test_results.get("all_passed", False):
            print("\n✅ Targets met, stopping iterations")
            break
    
    # Compile final results
    final_results = {
        "total_iterations": iteration,
        "cutoff_time": cutoff_time,
        "target_improvement": target_improvement,
        "iterations": all_results,
        "timestamp": datetime.now().isoformat()
    }
    
    # Save final results
    final_results_path = output_path / f"prototype_run_{cutoff_time}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(final_results_path, "w") as f:
        json.dump(final_results, f, indent=2, default=str)
    
    print("\n" + "="*60)
    print("PROTOTYPE RUN COMPLETED")
    print("="*60)
    print(f"Total iterations: {iteration}")
    print(f"Results saved to: {final_results_path}")
    print("="*60)
    
    return final_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full prototype cycle")
    parser.add_argument(
        "--cutoff-time",
        type=str,
        required=True,
        help="Cutoff date for train/test split"
    )
    parser.add_argument(
        "--update-data",
        action="store_true",
        help="Update data before training"
    )
    parser.add_argument(
        "--skip-optimization",
        action="store_true",
        help="Skip automatic optimization"
    )
    parser.add_argument(
        "--iterative",
        action="store_true",
        help="Run in iterative mode (multiple cycles)"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=1,
        help="Maximum number of iterations"
    )
    parser.add_argument(
        "--target-improvement",
        type=float,
        default=0.20,
        help="Target improvement over baseline (e.g., 0.20 means 20 percent)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory"
    )
    
    args = parser.parse_args()
    
    # Parse cutoff time
    cutoff_timestamp = parse_date_to_timestamp(args.cutoff_time)
    
    run_prototype(
        cutoff_time=cutoff_timestamp,
        update_data=args.update_data,
        skip_optimization=args.skip_optimization,
        iterative=args.iterative,
        max_iterations=args.max_iterations,
        target_improvement=args.target_improvement,
        output_dir=args.output_dir
    )
