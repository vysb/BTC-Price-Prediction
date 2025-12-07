"""Model that predicts price direction instead of profit."""

import numpy as np
import pandas as pd
import xgboost as xgb
from typing import Optional, Dict
import joblib

from app.models.base_model import BaseModel


class DirectionModel(BaseModel):
    """Model that predicts price direction (up/down/hold) and converts to profit estimates."""
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        direction_threshold: float = 0.01,
        confidence_threshold: float = 0.5,
        use_volatility_scaling: bool = True,
        **kwargs
    ):
        """Initialize direction prediction model.
        
        Args:
            direction_threshold: Minimum profit threshold to classify as up/down (default: 0.01 = 1%)
            confidence_threshold: Minimum probability threshold to classify as up/down (default: 0.5 = 50%)
            use_volatility_scaling: Use historical volatility to scale profit estimates
        """
        super().__init__(**kwargs)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.direction_threshold = direction_threshold
        self.confidence_threshold = confidence_threshold
        self.use_volatility_scaling = use_volatility_scaling
        
        self.model_up = None
        self.model_down = None
        self.model_hold = None
        self.historical_volatility = None  # For profit scaling
    
    def _create_model(self) -> xgb.XGBClassifier:
        """Create XGBoost classifier."""
        return xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            objective="binary:logistic",
            tree_method="hist"
        )
    
    def train(
        self,
        X: pd.DataFrame,
        y: Optional[pd.DataFrame] = None,
        profit_targets: Optional[pd.DataFrame] = None,
        validation_split: float = 0.2,
        **kwargs
    ) -> None:
        """Train direction prediction models."""
        if profit_targets is None:
            raise ValueError("profit_targets must be provided")
        
        self.feature_columns = list(X.columns)
        
        # Align X and profit_targets by index to ensure same length
        common_index = X.index.intersection(profit_targets.index)
        if len(common_index) == 0:
            raise ValueError("X and profit_targets must have overlapping indices")
        
        X = X.loc[common_index]
        profit_targets = profit_targets.loc[common_index]
        X_array = X.values
        
        # Calculate historical volatility for profit scaling
        if self.use_volatility_scaling:
            # Ensure profit_targets are numeric
            profit_targets_numeric = profit_targets.select_dtypes(include=[np.number])
            if len(profit_targets_numeric.columns) == 0:
                # Try to convert to numeric
                profit_targets_numeric = profit_targets.apply(pd.to_numeric, errors='coerce')
            
            # Estimate volatility from profit targets
            max_profits = profit_targets_numeric.max(axis=1)
            self.historical_volatility = max_profits.std()
            if self.historical_volatility == 0 or np.isnan(self.historical_volatility):
                self.historical_volatility = 0.02  # Default 2%
        
        # Ensure profit_targets are numeric before processing
        profit_targets = profit_targets.select_dtypes(include=[np.number])
        if "profit_buy" not in profit_targets.columns or "profit_sell" not in profit_targets.columns or "profit_hold" not in profit_targets.columns:
            # Try to convert to numeric
            profit_targets = profit_targets.apply(pd.to_numeric, errors='coerce')
            # Fill NaN with 0
            profit_targets = profit_targets.fillna(0.0)
        
        # Convert profit targets to direction labels with improved classification
        # Use threshold for more accurate classification
        direction_labels = []
        for idx in range(len(profit_targets)):
            buy = float(profit_targets.iloc[idx]["profit_buy"])
            sell = float(profit_targets.iloc[idx]["profit_sell"])
            hold = float(profit_targets.iloc[idx]["profit_hold"])
            
            # Improved classification: consider magnitude and relative differences
            max_profit = max(buy, sell, hold)
            second_max = sorted([buy, sell, hold])[-2]
            
            # Improved classification with configurable thresholds
            # Check if buy is significantly better
            buy_advantage = buy - max(sell, hold)
            sell_advantage = sell - max(buy, hold)
            
            if buy > sell and buy > hold and buy > self.direction_threshold:
                # Additional check: buy should be significantly better than alternatives
                if buy_advantage > self.direction_threshold * 0.5:
                    direction_labels.append(1)  # up
                else:
                    direction_labels.append(0)  # hold (weak signal)
            elif sell > buy and sell > hold and sell > self.direction_threshold:
                # Additional check: sell should be significantly better
                if sell_advantage > self.direction_threshold * 0.5:
                    direction_labels.append(-1)  # down
                else:
                    direction_labels.append(0)  # hold (weak signal)
            else:
                direction_labels.append(0)  # hold
        
        direction_labels = np.array(direction_labels)
        
        # Ensure X and y have the same length (should already be aligned by index)
        if len(X_array) != len(direction_labels):
            min_len = min(len(X_array), len(direction_labels))
            X_array = X_array[:min_len]
            direction_labels = direction_labels[:min_len]
            print(f"Warning: X and direction_labels had different lengths, truncated to {min_len}")
        
        # Split data
        split_idx = int(len(X_array) * (1 - validation_split))
        X_train = X_array[:split_idx]
        X_val = X_array[split_idx:]
        y_train = direction_labels[:split_idx]
        y_val = direction_labels[split_idx:]
        
        # Train models for each direction
        print("Training up model...")
        self.model_up = self._create_model()
        y_train_up = (y_train == 1).astype(int)
        y_val_up = (y_val == 1).astype(int)
        self.model_up.fit(
            X_train,
            y_train_up,
            eval_set=[(X_val, y_val_up)],
            verbose=False
        )
        
        print("Training down model...")
        self.model_down = self._create_model()
        y_train_down = (y_train == -1).astype(int)
        y_val_down = (y_val == -1).astype(int)
        self.model_down.fit(
            X_train,
            y_train_down,
            eval_set=[(X_val, y_val_down)],
            verbose=False
        )
        
        print("Training hold model...")
        self.model_hold = self._create_model()
        y_train_hold = (y_train == 0).astype(int)
        y_val_hold = (y_val == 0).astype(int)
        self.model_hold.fit(
            X_train,
            y_train_hold,
            eval_set=[(X_val, y_val_hold)],
            verbose=False
        )
        
        self.is_trained = True
        print("Direction model training completed")
    
    def predict_profit(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict profit by converting direction predictions with probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_ordered = X[self.feature_columns].values
        
        # Get probabilities for each direction
        prob_up = self.model_up.predict_proba(X_ordered)[:, 1]
        prob_down = self.model_down.predict_proba(X_ordered)[:, 1]
        prob_hold = self.model_hold.predict_proba(X_ordered)[:, 1]
        
        # Normalize probabilities to sum to 1
        total = prob_up + prob_down + prob_hold
        prob_up = prob_up / (total + 1e-8)
        prob_down = prob_down / (total + 1e-8)
        prob_hold = prob_hold / (total + 1e-8)
        
        # Convert to profit estimates using volatility scaling
        if self.use_volatility_scaling and self.historical_volatility is not None:
            # Use historical volatility to estimate expected movement
            expected_move = self.historical_volatility
        else:
            # Default expected move (2%)
            expected_move = 0.02
        
        # Calculate expected profit based on probabilities and expected move
        # Buy profit: positive if up, negative if down
        expected_profit_buy = prob_up * expected_move - prob_down * expected_move - 0.001  # fees
        
        # Sell profit: positive if down, negative if up
        expected_profit_sell = prob_down * expected_move - prob_up * expected_move - 0.001  # fees
        
        # Hold profit: always 0
        expected_profit_hold = 0.0
        
        # Scale by confidence (higher confidence = higher expected profit)
        confidence = np.maximum(prob_up, prob_down)  # Confidence in direction
        # Apply confidence threshold: only scale if above threshold
        confidence_multiplier = np.where(
            confidence >= self.confidence_threshold,
            0.5 + 0.5 * confidence,  # Scale from 0.5 to 1.0
            0.3  # Reduce profit estimate for low confidence
        )
        
        expected_profit_buy = expected_profit_buy * confidence_multiplier
        expected_profit_sell = expected_profit_sell * confidence_multiplier
        
        result = pd.DataFrame({
            "profit_buy": expected_profit_buy,
            "profit_sell": expected_profit_sell,
            "profit_hold": expected_profit_hold
        })
        
        # Store probabilities for use in strategies
        result["prob_up"] = prob_up
        result["prob_down"] = prob_down
        result["prob_hold"] = prob_hold
        result["confidence"] = confidence
        
        return result
    
    def predict_direction(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict direction probabilities directly (for strategies that need them)."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_ordered = X[self.feature_columns].values
        
        prob_up = self.model_up.predict_proba(X_ordered)[:, 1]
        prob_down = self.model_down.predict_proba(X_ordered)[:, 1]
        prob_hold = self.model_hold.predict_proba(X_ordered)[:, 1]
        
        # Normalize
        total = prob_up + prob_down + prob_hold
        prob_up = prob_up / (total + 1e-8)
        prob_down = prob_down / (total + 1e-8)
        prob_hold = prob_hold / (total + 1e-8)
        
        return pd.DataFrame({
            "prob_up": prob_up,
            "prob_down": prob_down,
            "prob_hold": prob_hold,
            "confidence": np.maximum(prob_up, prob_down)
        })
    
    def incremental_update(
        self,
        X_new: pd.DataFrame,
        y_new: Optional[pd.DataFrame] = None,
        profit_targets_new: Optional[pd.DataFrame] = None
    ) -> None:
        """Update model with new data."""
        if not self.is_trained:
            raise ValueError("Model must be trained before incremental update")
        
        if profit_targets_new is None:
            raise ValueError("profit_targets_new must be provided")
        
        # Convert to direction labels
        direction_labels = []
        for idx in range(len(profit_targets_new)):
            buy = profit_targets_new.iloc[idx]["profit_buy"]
            sell = profit_targets_new.iloc[idx]["profit_sell"]
            hold = profit_targets_new.iloc[idx]["profit_hold"]
            
            # Use same improved classification logic as in train
            max_profit = max(buy, sell, hold)
            
            if buy > sell and buy > hold and buy > self.direction_threshold:
                if buy - max(sell, hold) > self.direction_threshold * 0.5:
                    direction_labels.append(1)
                else:
                    direction_labels.append(0)
            elif sell > buy and sell > hold and sell > self.direction_threshold:
                if sell - max(buy, hold) > self.direction_threshold * 0.5:
                    direction_labels.append(-1)
                else:
                    direction_labels.append(0)
            else:
                direction_labels.append(0)
        
        direction_labels = np.array(direction_labels)
        X_array = X_new[self.feature_columns].values
        
        # Update models
        y_up = (direction_labels == 1).astype(int)
        y_down = (direction_labels == -1).astype(int)
        y_hold = (direction_labels == 0).astype(int)
        
        self.model_up.fit(X_array, y_up, xgb_model=self.model_up.get_booster())
        self.model_down.fit(X_array, y_down, xgb_model=self.model_down.get_booster())
        self.model_hold.fit(X_array, y_hold, xgb_model=self.model_hold.get_booster())
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance."""
        if not self.is_trained:
            return {}
        
        importance = self.model_up.feature_importances_
        return dict(zip(self.feature_columns, importance))
    
    def save(self, path: str) -> None:
        """Save model."""
        model_data = {
            "model_up": self.model_up,
            "model_down": self.model_down,
            "model_hold": self.model_hold,
            "feature_columns": self.feature_columns,
            "is_trained": self.is_trained,
            "params": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "learning_rate": self.learning_rate,
                "subsample": self.subsample,
                "colsample_bytree": self.colsample_bytree,
                "random_state": self.random_state,
            "direction_threshold": self.direction_threshold,
            "confidence_threshold": self.confidence_threshold,
            "use_volatility_scaling": self.use_volatility_scaling
            },
            "historical_volatility": self.historical_volatility
        }
        joblib.dump(model_data, path)
    
    def load(self, path: str) -> None:
        """Load model."""
        model_data = joblib.load(path)
        self.model_up = model_data["model_up"]
        self.model_down = model_data["model_down"]
        self.model_hold = model_data["model_hold"]
        self.feature_columns = model_data["feature_columns"]
        self.is_trained = model_data["is_trained"]
        
        params = model_data.get("params", {})
        self.n_estimators = params.get("n_estimators", 100)
        self.max_depth = params.get("max_depth", 6)
        self.learning_rate = params.get("learning_rate", 0.1)
        self.subsample = params.get("subsample", 0.8)
        self.colsample_bytree = params.get("colsample_bytree", 0.8)
        self.random_state = params.get("random_state", 42)
        self.direction_threshold = params.get("direction_threshold", 0.01)
        self.confidence_threshold = params.get("confidence_threshold", 0.5)
        self.use_volatility_scaling = params.get("use_volatility_scaling", True)
        self.historical_volatility = model_data.get("historical_volatility", None)
