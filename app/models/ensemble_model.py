"""Ensemble model combining multiple models."""

import numpy as np
import pandas as pd
from typing import List, Dict, Literal, Optional
from app.models.base_model import BaseModel


class EnsembleModel(BaseModel):
    """Ensemble model that combines multiple models with weighted averaging."""
    
    def __init__(
        self,
        models: List[BaseModel],
        method: Literal["weighted", "voting", "stacking"] = "weighted",
        weights: Optional[List[float]] = None,
        profit_threshold: float = 0.001,
        **kwargs
    ):
        """Initialize ensemble model.
        
        Args:
            models: List of models to ensemble
            method: Ensemble method (weighted, voting, stacking)
            weights: Optional weights for each model (auto-calculated if None)
            profit_threshold: Minimum expected profit to take action
        """
        super().__init__(**kwargs)
        self.models = models
        self.method = method
        self.weights = weights
        self.profit_threshold = profit_threshold
        self.feature_columns = None
    
    def _calculate_weights_from_profit(
        self,
        X_val: pd.DataFrame,
        profit_targets_val: pd.DataFrame
    ) -> List[float]:
        """Calculate model weights based on profit performance."""
        profits = []
        
        for model in self.models:
            if not model.is_trained:
                profits.append(0.0)
                continue
            
            try:
                profit_pred = model.predict_profit(X_val)
                # Calculate correlation with actual profit
                # Handle both DataFrame and array formats
                if isinstance(profit_targets_val, pd.DataFrame):
                    actual_profit = profit_targets_val[["profit_buy", "profit_sell", "profit_hold"]].max(axis=1).values
                else:
                    actual_profit = profit_targets_val.max(axis=1) if len(profit_targets_val.shape) > 1 else profit_targets_val
                
                if isinstance(profit_pred, pd.DataFrame):
                    predicted_profit = profit_pred[["profit_buy", "profit_sell", "profit_hold"]].max(axis=1).values
                else:
                    predicted_profit = profit_pred.max(axis=1) if len(profit_pred.shape) > 1 else profit_pred
                
                # Convert to numpy arrays and ensure numeric types
                actual_profit = np.array(actual_profit, dtype=float)
                predicted_profit = np.array(predicted_profit, dtype=float)
                
                # Remove NaN values
                mask = ~(np.isnan(actual_profit) | np.isnan(predicted_profit))
                if mask.sum() < 2:  # Need at least 2 points for correlation
                    profits.append(0.0)
                    continue
                
                actual_profit = actual_profit[mask]
                predicted_profit = predicted_profit[mask]
                
                # Use profit correlation as weight
                correlation = np.corrcoef(actual_profit, predicted_profit)[0, 1]
                if np.isnan(correlation):
                    correlation = 0.0
                profits.append(max(0, correlation))  # Ensure non-negative
            except Exception as e:
                print(f"Error calculating weight for model: {e}")
                profits.append(0.0)
        
        # Normalize weights
        total = sum(profits)
        if total > 0:
            weights = [p / total for p in profits]
        else:
            weights = [1.0 / len(profits)] * len(profits)
        
        return weights
    
    def train(
        self,
        X: pd.DataFrame,
        y: Optional[pd.DataFrame] = None,
        profit_targets: Optional[pd.DataFrame] = None,
        validation_split: float = 0.2,
        **kwargs
    ) -> None:
        """Train all models in ensemble."""
        if profit_targets is None:
            raise ValueError("profit_targets must be provided")
        
        self.feature_columns = list(X.columns)
        
        # Split data
        split_idx = int(len(X) * (1 - validation_split))
        X_train = X.iloc[:split_idx]
        X_val = X.iloc[split_idx:]
        profit_train = profit_targets.iloc[:split_idx]
        profit_val = profit_targets.iloc[split_idx:]
        
        # Train each model
        for i, model in enumerate(self.models):
            print(f"Training model {i+1}/{len(self.models)}...")
            try:
                model.train(
                    X_train,
                    profit_targets=profit_train,
                    validation_split=0.2,
                    **kwargs
                )
            except Exception as e:
                print(f"Error training model {i+1}: {e}")
                continue
        
        # Calculate weights if not provided
        if self.weights is None:
            print("Calculating model weights based on profit performance...")
            self.weights = self._calculate_weights_from_profit(X_val, profit_val)
            print(f"Model weights: {self.weights}")
        
        self.is_trained = True
        print("Ensemble training completed")
    
    def predict_profit(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict profit using ensemble of models."""
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before prediction")
        
        predictions = []
        valid_models = []
        valid_weights = []
        
        # Get predictions from all trained models
        for model, weight in zip(self.models, self.weights):
            if not model.is_trained:
                continue
            
            try:
                pred = model.predict_profit(X)
                predictions.append(pred)
                valid_models.append(model)
                valid_weights.append(weight)
            except Exception as e:
                print(f"Error getting prediction from model: {e}")
                continue
        
        if not predictions:
            raise ValueError("No valid model predictions available")
        
        # Normalize weights
        total_weight = sum(valid_weights)
        if total_weight > 0:
            valid_weights = [w / total_weight for w in valid_weights]
        else:
            valid_weights = [1.0 / len(valid_weights)] * len(valid_weights)
        
        # Combine predictions based on method
        if self.method == "weighted":
            # Weighted average
            result = pd.DataFrame(0.0, index=X.index, columns=["profit_buy", "profit_sell", "profit_hold"])
            for pred, weight in zip(predictions, valid_weights):
                result += pred * weight
        
        elif self.method == "voting":
            # Majority voting on best action
            actions = []
            for pred in predictions:
                actions.append(pred.idxmax(axis=1).str.replace("profit_", ""))
            
            # Count votes
            result = pd.DataFrame(0.0, index=X.index, columns=["profit_buy", "profit_sell", "profit_hold"])
            for i, action in enumerate(actions):
                weight = valid_weights[i]
                for idx, act in action.items():
                    result.loc[idx, f"profit_{act}"] += weight
        
        else:  # stacking
            # Use average (simplified stacking)
            result = pd.DataFrame(0.0, index=X.index, columns=["profit_buy", "profit_sell", "profit_hold"])
            for pred, weight in zip(predictions, valid_weights):
                result += pred * weight
        
        return result
    
    def predict_action(self, X: pd.DataFrame) -> np.ndarray:
        """Predict best action with profit threshold."""
        profit_pred = self.predict_profit(X)
        
        # Find best action
        best_profit = profit_pred.max(axis=1)
        best_action = profit_pred.idxmax(axis=1).str.replace("profit_", "")
        
        # Apply threshold: hold if profit is too low
        best_action[best_profit < self.profit_threshold] = "hold"
        
        return best_action.values
    
    def incremental_update(
        self,
        X_new: pd.DataFrame,
        y_new: Optional[pd.DataFrame] = None,
        profit_targets_new: Optional[pd.DataFrame] = None
    ) -> None:
        """Update all models in ensemble."""
        for model in self.models:
            if model.is_trained:
                try:
                    model.incremental_update(X_new, y_new, profit_targets_new)
                except Exception as e:
                    print(f"Error updating model: {e}")
                    continue
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get combined feature importance from all models."""
        importances = {}
        
        for model, weight in zip(self.models, self.weights):
            if not model.is_trained:
                continue
            
            try:
                model_importance = model.get_feature_importance()
                if model_importance:
                    for feature, importance in model_importance.items():
                        importances[feature] = importances.get(feature, 0) + importance * weight
            except Exception:
                continue
        
        return importances
    
    def save(self, path: str) -> None:
        """Save ensemble model."""
        import joblib
        # Save each model separately
        model_paths = []
        for i, model in enumerate(self.models):
            model_path = path.replace(".pkl", f"_model_{i}.pkl")
            model.save(model_path)
            model_paths.append(model_path)
        
        ensemble_data = {
            "model_paths": model_paths,
            "method": self.method,
            "weights": self.weights,
            "profit_threshold": self.profit_threshold,
            "feature_columns": self.feature_columns,
            "is_trained": self.is_trained
        }
        joblib.dump(ensemble_data, path)
    
    def load(self, path: str) -> None:
        """Load ensemble model."""
        import joblib
        ensemble_data = joblib.load(path)
        
        # Load each model
        for i, model_path in enumerate(ensemble_data["model_paths"]):
            if i < len(self.models):
                self.models[i].load(model_path)
        
        self.method = ensemble_data["method"]
        self.weights = ensemble_data["weights"]
        self.profit_threshold = ensemble_data["profit_threshold"]
        self.feature_columns = ensemble_data["feature_columns"]
        self.is_trained = ensemble_data["is_trained"]
