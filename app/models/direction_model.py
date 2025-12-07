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
        **kwargs
    ):
        """Initialize direction prediction model."""
        super().__init__(**kwargs)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        
        self.model_up = None
        self.model_down = None
        self.model_hold = None
    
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
        X_array = X.values
        
        # Convert profit targets to direction labels
        # If profit_buy > profit_sell and profit_buy > profit_hold -> up
        # If profit_sell > profit_buy and profit_sell > profit_hold -> down
        # Otherwise -> hold
        
        direction_labels = []
        for idx in range(len(profit_targets)):
            buy = profit_targets.iloc[idx]["profit_buy"]
            sell = profit_targets.iloc[idx]["profit_sell"]
            hold = profit_targets.iloc[idx]["profit_hold"]
            
            if buy > sell and buy > hold and buy > 0.01:
                direction_labels.append(1)  # up
            elif sell > buy and sell > hold and sell > 0.01:
                direction_labels.append(-1)  # down
            else:
                direction_labels.append(0)  # hold
        
        direction_labels = np.array(direction_labels)
        
        # Split data
        split_idx = int(len(X) * (1 - validation_split))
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
        """Predict profit by converting direction predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_ordered = X[self.feature_columns].values
        
        # Get probabilities
        prob_up = self.model_up.predict_proba(X_ordered)[:, 1]
        prob_down = self.model_down.predict_proba(X_ordered)[:, 1]
        prob_hold = self.model_hold.predict_proba(X_ordered)[:, 1]
        
        # Normalize probabilities
        total = prob_up + prob_down + prob_hold
        prob_up = prob_up / (total + 1e-8)
        prob_down = prob_down / (total + 1e-8)
        prob_hold = prob_hold / (total + 1e-8)
        
        # Convert to profit estimates
        # Use expected profit based on probabilities
        # Assume up = +2%, down = -2%, hold = 0%
        expected_profit_buy = prob_up * 0.02 - prob_down * 0.02 - 0.001  # fees
        expected_profit_sell = prob_down * 0.02 - prob_up * 0.02 - 0.001  # fees
        expected_profit_hold = 0.0
        
        return pd.DataFrame({
            "profit_buy": expected_profit_buy,
            "profit_sell": expected_profit_sell,
            "profit_hold": expected_profit_hold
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
            
            if buy > sell and buy > hold and buy > 0.01:
                direction_labels.append(1)
            elif sell > buy and sell > hold and sell > 0.01:
                direction_labels.append(-1)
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
                "random_state": self.random_state
            }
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
