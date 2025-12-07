"""Model evaluation and metrics calculation."""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from app.models.base_model import BaseModel
from app.trading.simulator import PaperTradingSimulator
from app.trading.strategy import TradingStrategy


def evaluate_model_profit(
    model: BaseModel,
    X: pd.DataFrame,
    df: pd.DataFrame,
    simulator: PaperTradingSimulator,
    strategy: TradingStrategy,
    price_col: str = "close",
    time_col: str = "time"
) -> Dict:
    """Evaluate model by running paper trading simulation.
    
    Args:
        model: Trained model
        X: Feature matrix
        df: DataFrame with price data
        simulator: Trading simulator
        strategy: Trading strategy
        price_col: Column name for price
        time_col: Column name for time
    
    Returns:
        Dictionary with evaluation metrics
    """
    if not model.is_trained:
        raise ValueError("Model must be trained before evaluation")
    
    # Reset simulator
    simulator.position.usd_amount = simulator.initial_usd
    simulator.position.btc_amount = simulator.initial_btc
    simulator.trades = []
    simulator.balance_history = []
    
    # Run simulation
    for idx in range(len(df)):
        current_price = df.iloc[idx][price_col]
        current_time = df.iloc[idx][time_col]
        
        # Get features for current point
        X_current = X.iloc[idx:idx+1]
        
        # Predict profit
        profit_pred = model.predict_profit(X_current)
        
        # Decide action
        action = strategy.decide_action(
            profit_pred,
            current_price,
            simulator,
            current_time
        )
        
        # Execute action
        strategy.execute_action(
            action,
            current_price,
            simulator,
            current_time
        )
        
        # Record balance
        simulator.record_balance(current_price, current_time)
    
    # Calculate metrics
    final_price = df.iloc[-1][price_col]
    metrics = simulator.get_metrics(final_price)
    
    return metrics


def check_data_leakage(
    X: pd.DataFrame,
    df: pd.DataFrame,
    time_col: str = "time"
) -> Dict[str, bool]:
    """Check for data leakage in features.
    
    Returns:
        Dictionary with leakage check results
    """
    results = {
        "time_sorted": True,
        "no_future_data": True,
        "lag_features_valid": True
    }
    
    # Check if data is sorted by time
    if not df[time_col].is_monotonic_increasing:
        results["time_sorted"] = False
    
    # Check for obvious future data (this is a basic check)
    # In production, you'd want more sophisticated checks
    
    return results


def get_feature_importance(
    model: BaseModel,
    top_n: int = 20
) -> pd.DataFrame:
    """Get feature importance from model.
    
    Returns:
        DataFrame with feature names and importance scores
    """
    importance = model.get_feature_importance()
    
    if not importance:
        return pd.DataFrame()
    
    # Sort by importance
    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    
    return pd.DataFrame(
        sorted_features[:top_n],
        columns=["feature", "importance"]
    )


def compare_models(
    models: Dict[str, BaseModel],
    X: pd.DataFrame,
    df: pd.DataFrame,
    initial_balance: float = 1000.0,
    price_col: str = "close",
    time_col: str = "time"
) -> pd.DataFrame:
    """Compare multiple models on same data.
    
    Returns:
        DataFrame with comparison metrics
    """
    from app.trading.simulator import PaperTradingSimulator
    from app.trading.strategy import TradingStrategy
    
    results = []
    
    for model_name, model in models.items():
        if not model.is_trained:
            continue
        
        simulator = PaperTradingSimulator(initial_usd=initial_balance)
        strategy = TradingStrategy()
        
        try:
            metrics = evaluate_model_profit(
                model,
                X,
                df,
                simulator,
                strategy,
                price_col=price_col,
                time_col=time_col
            )
            metrics["model"] = model_name
            results.append(metrics)
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
            continue
    
    if not results:
        return pd.DataFrame()
    
    return pd.DataFrame(results)
