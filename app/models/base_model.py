"""Base model class for trading prediction models."""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Base class for all trading prediction models."""
    
    def __init__(self, **kwargs):
        """Initialize model with parameters."""
        self.model = None
        self.is_trained = False
        self.feature_columns = None
    
    @abstractmethod
    def train(
        self,
        X: pd.DataFrame,
        y: Optional[pd.DataFrame] = None,
        profit_targets: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> None:
        """Train the model.
        
        Args:
            X: Feature matrix
            y: Target labels (optional, for classification)
            profit_targets: DataFrame with profit_buy, profit_sell, profit_hold columns
        """
        pass
    
    @abstractmethod
    def predict_profit(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict expected profit for each action (buy/sell/hold).
        
        Returns:
            DataFrame with columns: profit_buy, profit_sell, profit_hold
        """
        pass
    
    def predict_action(self, X: pd.DataFrame) -> np.ndarray:
        """Predict best action based on expected profit.
        
        Returns:
            Array of actions: 'buy', 'sell', or 'hold'
        """
        profit_pred = self.predict_profit(X)
        actions = profit_pred.idxmax(axis=1).str.replace("profit_", "")
        return actions.values
    
    @abstractmethod
    def incremental_update(
        self,
        X_new: pd.DataFrame,
        y_new: Optional[pd.DataFrame] = None,
        profit_targets_new: Optional[pd.DataFrame] = None
    ) -> None:
        """Update model with new data (incremental learning)."""
        pass
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance if available."""
        return None
    
    def save(self, path: str) -> None:
        """Save model to file."""
        raise NotImplementedError("Subclass must implement save method")
    
    def load(self, path: str) -> None:
        """Load model from file."""
        raise NotImplementedError("Subclass must implement load method")
