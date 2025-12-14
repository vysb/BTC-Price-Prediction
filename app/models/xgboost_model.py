"""XGBoost model for profit prediction."""

import numpy as np
import pandas as pd
import xgboost as xgb
from typing import Optional, Dict
import joblib

from app.models.base_model import BaseModel


class XGBoostProfitModel(BaseModel):
    """XGBoost model that predicts profit for each action."""
    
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
        """Initialize XGBoost model."""
        super().__init__(**kwargs)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        
        # Separate models for each action
        self.model_buy = None
        self.model_sell = None
        self.model_hold = None
    
    def _create_model(self) -> xgb.XGBRegressor:
        """Create XGBoost regressor with profit-focused objective."""
        return xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            objective="reg:squarederror",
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
        """Train XGBoost models for each action."""
        if profit_targets is None:
            raise ValueError("profit_targets must be provided for training")
        
        required_cols = ["profit_buy", "profit_sell", "profit_hold"]
        for col in required_cols:
            if col not in profit_targets.columns:
                raise ValueError(f"profit_targets must contain {col}")
        
        self.feature_columns = list(X.columns)
        X_array = X.values
        
        # Get sample weights if provided
        sample_weight = kwargs.get("sample_weight", None)
        
        # Split data for validation
        split_idx = int(len(X) * (1 - validation_split))
        X_train = X_array[:split_idx]
        X_val = X_array[split_idx:]
        
        profit_train = profit_targets.iloc[:split_idx]
        profit_val = profit_targets.iloc[split_idx:]
        
        # Split sample weights if provided
        sample_weight_train = None
        if sample_weight is not None:
            sample_weight_train = sample_weight[:split_idx]
        
        # Train separate models for each action
        print("Training buy model...")
        self.model_buy = self._create_model()
        fit_kwargs = {}
        if sample_weight_train is not None:
            fit_kwargs["sample_weight"] = sample_weight_train
        self.model_buy.fit(
            X_train,
            profit_train["profit_buy"].values,
            eval_set=[(X_val, profit_val["profit_buy"].values)],
            verbose=False,
            **fit_kwargs
        )
        
        print("Training sell model...")
        self.model_sell = self._create_model()
        self.model_sell.fit(
            X_train,
            profit_train["profit_sell"].values,
            eval_set=[(X_val, profit_val["profit_sell"].values)],
            verbose=False,
            **fit_kwargs
        )
        
        print("Training hold model...")
        self.model_hold = self._create_model()
        self.model_hold.fit(
            X_train,
            profit_train["profit_hold"].values,
            eval_set=[(X_val, profit_val["profit_hold"].values)],
            verbose=False,
            **fit_kwargs
        )
        
        self.is_trained = True
        print("Training completed")
    
    def predict_profit(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict expected profit for each action."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Ensure same feature order
        X_ordered = X[self.feature_columns].values
        
        profit_buy = self.model_buy.predict(X_ordered)
        profit_sell = self.model_sell.predict(X_ordered)
        profit_hold = self.model_hold.predict(X_ordered)
        
        return pd.DataFrame({
            "profit_buy": profit_buy,
            "profit_sell": profit_sell,
            "profit_hold": profit_hold
        })
    
    def incremental_update(
        self,
        X_new: pd.DataFrame,
        y_new: Optional[pd.DataFrame] = None,
        profit_targets_new: Optional[pd.DataFrame] = None
    ) -> None:
        """Update model with new data using incremental learning."""
        if not self.is_trained:
            raise ValueError("Model must be trained before incremental update")
        
        if profit_targets_new is None:
            raise ValueError("profit_targets_new must be provided")
        
        X_array = X_new[self.feature_columns].values
        
        # Update each model
        self.model_buy.fit(
            X_array,
            profit_targets_new["profit_buy"].values,
            xgb_model=self.model_buy.get_booster()
        )
        
        self.model_sell.fit(
            X_array,
            profit_targets_new["profit_sell"].values,
            xgb_model=self.model_sell.get_booster()
        )
        
        self.model_hold.fit(
            X_array,
            profit_targets_new["profit_hold"].values,
            xgb_model=self.model_hold.get_booster()
        )
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from buy model."""
        if not self.is_trained:
            return {}
        
        importance = self.model_buy.feature_importances_
        return dict(zip(self.feature_columns, importance))
    
    def save(self, path: str) -> None:
        """Save model to file."""
        model_data = {
            "model_buy": self.model_buy,
            "model_sell": self.model_sell,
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
        """Load model from file."""
        model_data = joblib.load(path)
        self.model_buy = model_data["model_buy"]
        self.model_sell = model_data["model_sell"]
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
