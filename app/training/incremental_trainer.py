"""Incremental training with profit-based learning."""

import pandas as pd
import numpy as np
from typing import Optional
from app.models.base_model import BaseModel
from app.feature_engineering import calculate_profit_targets, prepare_features


class IncrementalTrainer:
    """Manages incremental training of models with profit focus."""
    
    def __init__(
        self,
        model: BaseModel,
        horizon: int = 24,
        buy_threshold: float = 0.02,
        sell_threshold: float = 0.02,
        fees: float = 0.001
    ):
        """Initialize incremental trainer.
        
        Args:
            model: Model to train
            horizon: Prediction horizon in periods
            buy_threshold: Threshold for buy signal
            sell_threshold: Threshold for sell signal
            fees: Trading fees
        """
        self.model = model
        self.horizon = horizon
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.fees = fees
        self.training_data_buffer: list[pd.DataFrame] = []
    
    def calculate_profit_targets_safe(
        self,
        df: pd.DataFrame,
        current_idx: int
    ) -> pd.DataFrame:
        """Calculate profit targets without data leakage.
        
        Only uses data up to current_idx to calculate targets.
        """
        # Use only data up to current point
        df_safe = df.iloc[:current_idx + 1].copy()
        
        # Calculate profit targets
        profit_targets = calculate_profit_targets(
            df_safe,
            horizon=self.horizon,
            buy_threshold=self.buy_threshold,
            sell_threshold=self.sell_threshold,
            fees=self.fees
        )
        
        return profit_targets
    
    def train_initial(
        self,
        X: pd.DataFrame,
        df_full: pd.DataFrame,
        cutoff_idx: int,
        validation_split: float = 0.2
    ) -> None:
        """Train model on initial data up to cutoff.
        
        Args:
            X: Feature matrix
            df_full: Full dataframe with price data
            cutoff_idx: Index to cut off training data
            validation_split: Fraction for validation
        """
        # Get data up to cutoff
        X_train = X.iloc[:cutoff_idx].copy()
        df_train = df_full.iloc[:cutoff_idx].copy()
        
        # Calculate profit targets (without future data)
        profit_targets = self.calculate_profit_targets_safe(df_train, len(df_train) - 1)
        
        # Remove rows where profit targets couldn't be calculated
        valid_idx = profit_targets.index.intersection(X_train.index)
        X_train = X_train.loc[valid_idx]
        profit_targets = profit_targets.loc[valid_idx]
        
        # Train model
        print(f"Training initial model on {len(X_train)} samples...")
        self.model.train(
            X_train,
            profit_targets=profit_targets,
            validation_split=validation_split
        )
        
        print("Initial training completed")
    
    def add_data_point(
        self,
        X_new: pd.DataFrame,
        df_new: pd.DataFrame
    ) -> None:
        """Add new data point to buffer."""
        self.training_data_buffer.append({
            "X": X_new,
            "df": df_new
        })
    
    def retrain(
        self,
        X_full: pd.DataFrame,
        df_full: pd.DataFrame,
        current_idx: int,
        full_retrain: bool = False
    ) -> None:
        """Retrain model with new data.
        
        Args:
            X_full: Full feature matrix
            df_full: Full dataframe
            current_idx: Current index (only use data up to this)
            full_retrain: If True, retrain on all data; if False, incremental update
        """
        # Get data up to current point (no future data)
        X_train = X_full.iloc[:current_idx + 1].copy()
        df_train = df_full.iloc[:current_idx + 1].copy()
        
        # Calculate profit targets
        profit_targets = self.calculate_profit_targets_safe(df_train, current_idx)
        
        # Remove invalid rows
        valid_idx = profit_targets.index.intersection(X_train.index)
        X_train = X_train.loc[valid_idx]
        profit_targets = profit_targets.loc[valid_idx]
        
        if len(X_train) == 0:
            print("No valid data for retraining")
            return
        
        if full_retrain:
            # Full retrain on all data
            print(f"Full retraining on {len(X_train)} samples...")
            self.model.train(
                X_train,
                profit_targets=profit_targets,
                validation_split=0.1
            )
        else:
            # Incremental update
            print(f"Incremental update with {len(X_train)} samples...")
            try:
                self.model.incremental_update(
                    X_train,
                    profit_targets_new=profit_targets
                )
            except Exception as e:
                print(f"Incremental update failed: {e}. Performing full retrain...")
                self.model.train(
                    X_train,
                    profit_targets=profit_targets,
                    validation_split=0.1
                )
        
        print("Retraining completed")
