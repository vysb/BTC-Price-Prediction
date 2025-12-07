"""Ensemble model combining multiple models."""

import numpy as np
import pandas as pd
from typing import List, Dict, Literal, Optional
from sklearn.linear_model import Ridge
from app.models.base_model import BaseModel


class EnsembleModel(BaseModel):
    """Ensemble model that combines multiple models with weighted averaging."""
    
    def __init__(
        self,
        models: List[BaseModel],
        method: Literal["weighted", "voting", "stacking", "dynamic", "diversity"] = "weighted",
        weights: Optional[List[float]] = None,
        profit_threshold: float = 0.001,
        use_diversity_selection: bool = False,
        **kwargs
    ):
        """Initialize ensemble model.
        
        Args:
            models: List of models to ensemble
            method: Ensemble method (weighted, voting, stacking, dynamic, diversity)
            weights: Optional weights for each model (auto-calculated if None)
            profit_threshold: Minimum expected profit to take action
            use_diversity_selection: Use diversity-based model selection
        """
        super().__init__(**kwargs)
        self.models = models
        self.method = method
        self.weights = weights
        self.profit_threshold = profit_threshold
        self.use_diversity_selection = use_diversity_selection
        self.feature_columns = None
        self.meta_model = None  # For stacking
        self.recent_performance = []  # For dynamic weights
        self.selected_models = None  # For diversity selection
    
    def _calculate_weights_from_profit(
        self,
        X_val: pd.DataFrame,
        profit_targets_val: pd.DataFrame
    ) -> List[float]:
        """Calculate model weights based on profit performance.
        
        Works with both profit-based models and direction models (which also implement predict_profit).
        """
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
                    # For direction models, use profit columns (they're always present)
                    profit_cols = ["profit_buy", "profit_sell", "profit_hold"]
                    available_cols = [col for col in profit_cols if col in profit_pred.columns]
                    if available_cols:
                        predicted_profit = profit_pred[available_cols].max(axis=1).values
                    else:
                        # Fallback: use first numeric column
                        numeric_cols = profit_pred.select_dtypes(include=[np.number]).columns
                        if len(numeric_cols) > 0:
                            predicted_profit = profit_pred[numeric_cols[0]].values
                        else:
                            profits.append(0.0)
                            continue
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
    
    def _calculate_diversity_weights(
        self,
        X_val: pd.DataFrame,
        profit_targets_val: pd.DataFrame
    ) -> tuple[List[float], List[int]]:
        """Calculate weights based on model diversity (different errors)."""
        predictions = []
        valid_indices = []
        
        for i, model in enumerate(self.models):
            if not model.is_trained:
                continue
            
            try:
                pred = model.predict_profit(X_val)
                predictions.append(pred)
                valid_indices.append(i)
            except Exception:
                continue
        
        if len(predictions) < 2:
            # Not enough models for diversity
            return [1.0 / len(valid_indices)] * len(valid_indices), valid_indices
        
        # Calculate prediction errors
        # Ensure all predictions have the same index as X_val
        actual_profit = profit_targets_val.max(axis=1).values
        
        # Align all predictions to the same index
        aligned_predictions = []
        for pred in predictions:
            if isinstance(pred, pd.DataFrame):
                # Reindex to match X_val index
                pred_aligned = pred.reindex(X_val.index, fill_value=0.0)
                predicted_profit = pred_aligned.max(axis=1).values
            else:
                # Convert to array and ensure same length
                if isinstance(pred, np.ndarray):
                    if len(pred.shape) > 1:
                        predicted_profit = pred.max(axis=1)
                    else:
                        predicted_profit = pred
                else:
                    predicted_profit = np.array(pred)
                
                # Ensure same length as actual_profit
                if len(predicted_profit) != len(actual_profit):
                    min_len = min(len(predicted_profit), len(actual_profit))
                    predicted_profit = predicted_profit[:min_len]
                    actual_profit_aligned = actual_profit[:min_len]
                else:
                    actual_profit_aligned = actual_profit
            
            aligned_predictions.append(predicted_profit)
        
        # Recalculate actual_profit if it was truncated
        if len(aligned_predictions) > 0:
            min_len = min(len(actual_profit), min(len(p) for p in aligned_predictions))
            actual_profit = actual_profit[:min_len]
            aligned_predictions = [p[:min_len] for p in aligned_predictions]
        
        errors = []
        for predicted_profit in aligned_predictions:
            # Ensure same length
            if len(predicted_profit) != len(actual_profit):
                min_len = min(len(predicted_profit), len(actual_profit))
                error = np.abs(actual_profit[:min_len] - predicted_profit[:min_len])
            else:
                error = np.abs(actual_profit - predicted_profit)
            errors.append(error)
        
        errors = np.array(errors)
        
        # Calculate pairwise correlations of errors (diversity)
        # Models with different errors are more diverse
        diversity_scores = []
        for i in range(len(errors)):
            diversity = 0.0
            for j in range(len(errors)):
                if i != j:
                    # Lower correlation = higher diversity
                    corr = np.corrcoef(errors[i], errors[j])[0, 1]
                    if not np.isnan(corr):
                        diversity += (1 - abs(corr))
            diversity_scores.append(diversity)
        
        # Also consider individual performance
        performance_scores = []
        for i, predicted_profit in enumerate(aligned_predictions):
            # Ensure same length
            if len(predicted_profit) != len(actual_profit):
                min_len = min(len(predicted_profit), len(actual_profit))
                pred_aligned = predicted_profit[:min_len]
                actual_aligned = actual_profit[:min_len]
            else:
                pred_aligned = predicted_profit
                actual_aligned = actual_profit
            
            mask = ~(np.isnan(actual_aligned) | np.isnan(pred_aligned))
            if mask.sum() < 2:
                performance_scores.append(0.0)
                continue
            
            corr = np.corrcoef(actual_aligned[mask], pred_aligned[mask])[0, 1]
            performance_scores.append(max(0, corr) if not np.isnan(corr) else 0.0)
        
        # Combine diversity and performance
        combined_scores = [
            d * 0.3 + p * 0.7  # Weight performance more
            for d, p in zip(diversity_scores, performance_scores)
        ]
        
        # Normalize
        total = sum(combined_scores)
        if total > 0:
            weights = [s / total for s in combined_scores]
        else:
            weights = [1.0 / len(combined_scores)] * len(combined_scores)
        
        return weights, valid_indices
    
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
            if self.method == "diversity" or self.use_diversity_selection:
                print("Calculating model weights based on diversity and performance...")
                self.weights, self.selected_models = self._calculate_diversity_weights(X_val, profit_val)
                print(f"Model weights: {self.weights}")
                print(f"Selected models: {self.selected_models}")
            else:
                print("Calculating model weights based on profit performance...")
                self.weights = self._calculate_weights_from_profit(X_val, profit_val)
                print(f"Model weights: {self.weights}")
        
        # Train stacking meta-model if needed
        if self.method == "stacking":
            print("Training stacking meta-model...")
            self._train_stacking_meta_model(X_train, X_val, profit_train, profit_val)
        
        self.is_trained = True
        print("Ensemble training completed")
    
    def _train_stacking_meta_model(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
        profit_train: pd.DataFrame,
        profit_val: pd.DataFrame
    ) -> None:
        """Train meta-model for stacking."""
        # Get base model predictions on validation set
        meta_features = []
        
        for model in self.models:
            if not model.is_trained:
                continue
            
            try:
                pred = model.predict_profit(X_val)
                # Use all three profit predictions as features
                meta_features.append(pred.values)
            except Exception:
                continue
        
        if len(meta_features) == 0:
            print("Warning: No valid predictions for stacking, using weighted average")
            self.meta_model = None
            return
        
        # Stack predictions horizontally
        X_meta = np.hstack(meta_features)
        y_meta = profit_val.max(axis=1).values  # Target: best profit
        
        # Train simple meta-model (Ridge regression)
        self.meta_model = Ridge(alpha=1.0)
        self.meta_model.fit(X_meta, y_meta)
        
        # Store which models were used
        self.stacking_model_indices = list(range(len(meta_features)))
    
    def _update_dynamic_weights(self, X_recent: pd.DataFrame, profit_targets_recent: pd.DataFrame) -> None:
        """Update weights based on recent performance."""
        if len(X_recent) == 0:
            return
        
        recent_weights = self._calculate_weights_from_profit(X_recent, profit_targets_recent)
        
        # Exponential moving average of weights
        alpha = 0.3  # Smoothing factor
        if self.weights is None:
            self.weights = recent_weights
        else:
            # Ensure same length
            min_len = min(len(self.weights), len(recent_weights))
            for i in range(min_len):
                self.weights[i] = alpha * recent_weights[i] + (1 - alpha) * self.weights[i]
    
    def predict_profit(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict profit using ensemble of models."""
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before prediction")
        
        predictions = []
        valid_models = []
        valid_weights = []
        model_indices = []
        
        # Select models based on diversity if enabled
        models_to_use = self.models
        weights_to_use = self.weights
        
        if self.use_diversity_selection and self.selected_models is not None:
            models_to_use = [self.models[i] for i in self.selected_models]
            weights_to_use = [self.weights[i] for i in self.selected_models]
            if len(weights_to_use) > 0:
                total = sum(weights_to_use)
                if total > 0:
                    weights_to_use = [w / total for w in weights_to_use]
        
        # Get predictions from all trained models
        for idx, (model, weight) in enumerate(zip(models_to_use, weights_to_use)):
            if not model.is_trained:
                continue
            
            try:
                pred = model.predict_profit(X)
                predictions.append(pred)
                valid_models.append(model)
                valid_weights.append(weight)
                model_indices.append(idx)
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
        if self.method == "weighted" or self.method == "dynamic":
            # Weighted average
            # Ensure all predictions have the required columns
            required_cols = ["profit_buy", "profit_sell", "profit_hold"]
            result = pd.DataFrame(0.0, index=X.index, columns=required_cols)
            
            for pred, weight in zip(predictions, valid_weights):
                # Handle direction models that may have additional columns
                pred_cols = [col for col in required_cols if col in pred.columns]
                if pred_cols:
                    result[pred_cols] += pred[pred_cols] * weight
                else:
                    # Fallback: try to map columns
                    if "profit_buy" in pred.columns or "buy" in pred.columns:
                        buy_col = "profit_buy" if "profit_buy" in pred.columns else "buy"
                        result["profit_buy"] += pred[buy_col] * weight
                    if "profit_sell" in pred.columns or "sell" in pred.columns:
                        sell_col = "profit_sell" if "profit_sell" in pred.columns else "sell"
                        result["profit_sell"] += pred[sell_col] * weight
                    if "profit_hold" in pred.columns or "hold" in pred.columns:
                        hold_col = "profit_hold" if "profit_hold" in pred.columns else "hold"
                        result["profit_hold"] += pred[hold_col] * weight
        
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
        
        elif self.method == "stacking" and self.meta_model is not None:
            # Stacking with meta-model
            # Get base predictions
            meta_features = []
            for pred in predictions:
                meta_features.append(pred.values)
            
            X_meta = np.hstack(meta_features)
            
            # Predict with meta-model
            meta_prediction = self.meta_model.predict(X_meta)
            
            # Convert to profit format (simplified: use weighted average scaled by meta prediction)
            result = pd.DataFrame(0.0, index=X.index, columns=["profit_buy", "profit_sell", "profit_hold"])
            for pred, weight in zip(predictions, valid_weights):
                result += pred * weight
            
            # Scale by meta-model prediction
            max_profit = result.max(axis=1).values
            scale_factor = meta_prediction / (max_profit + 1e-8)
            result = result.multiply(scale_factor, axis=0)
        
        else:  # Default to weighted average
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
        
        # Update dynamic weights if method is dynamic
        if self.method == "dynamic" and profit_targets_new is not None:
            self._update_dynamic_weights(X_new, profit_targets_new)
    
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
