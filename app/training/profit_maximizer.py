"""Training module for profit maximization."""

import pandas as pd
import numpy as np
from typing import Optional
from app.models.base_model import BaseModel
from app.feature_engineering_v2 import prepare_features_v2


class ProfitMaximizerTrainer:
    """Trainer that maximizes profit from buy-sell pairs."""
    
    def __init__(
        self,
        model: BaseModel,
        horizon: int = 24,
        fees: float = 0.001,
        profit_weight_power: float = 2.0
    ):
        """Initialize profit maximizer trainer.
        
        Args:
            model: Model to train
            horizon: Prediction horizon
            fees: Trading fees
            profit_weight_power: Power for profit-based weighting (higher = more weight on profitable examples)
        """
        self.model = model
        self.horizon = horizon
        self.fees = fees
        self.profit_weight_power = profit_weight_power
    
    def calculate_profit_targets_for_training(
        self,
        df: pd.DataFrame,
        price_col: str = "close",
        use_extrema_labeling: bool = True,
        volatility_window: int = 30,
        volatility_multiplier: float = 1.5,
        base_threshold: float = 0.01,
        extrema_window: int = 5,
        min_distance: int = 3,
        min_profit_ratio: float = 0.01
    ) -> pd.DataFrame:
        """Calculate profit targets for training data.
        
        Args:
            df: Training DataFrame
            price_col: Column name for price
            use_extrema_labeling: If True, use extrema-based labeling instead of simple future returns
            volatility_window: Window for volatility calculation (if use_extrema_labeling)
            volatility_multiplier: Multiplier for adaptive threshold (if use_extrema_labeling)
            base_threshold: Base threshold for extrema detection (if use_extrema_labeling)
            extrema_window: Window size for local extrema (if use_extrema_labeling)
            min_distance: Minimum distance between extrema (if use_extrema_labeling)
            min_profit_ratio: Minimum profit ratio for pairs (if use_extrema_labeling)
        
        Returns:
            DataFrame with profit_buy, profit_sell, profit_hold columns
        """
        df = df.copy()
        df = df.sort_values("time").reset_index(drop=True)
        
        # Initialize profit columns
        df["profit_buy"] = 0.0
        df["profit_sell"] = 0.0
        df["profit_hold"] = 0.0
        
        if use_extrema_labeling:
            # Use extrema-based labeling for training data
            from app.training.labeling_strategy import label_test_data_with_extrema
            
            # Label training data with extrema
            df_labeled = label_test_data_with_extrema(
                df,
                price_col=price_col,
                volatility_window=volatility_window,
                volatility_multiplier=volatility_multiplier,
                base_threshold=base_threshold,
                extrema_window=extrema_window,
                min_distance=min_distance,
                fees=self.fees,
                min_profit_ratio=min_profit_ratio
            )
            
            # Convert labels to profit targets
            # For buy signals: set high profit_buy, low profit_sell and profit_hold
            # For sell signals: set high profit_sell, low profit_buy and profit_hold
            # For others: set all to 0 (hold is best)
            
            buy_mask = df_labeled["buy_signal"] == 1
            sell_mask = df_labeled["sell_signal"] == 1
            
            # For buy signals: profit_buy = expected_profit, others = -fees (penalty)
            df.loc[buy_mask, "profit_buy"] = df_labeled.loc[buy_mask, "expected_profit"].fillna(0.0)
            df.loc[buy_mask, "profit_sell"] = -self.fees
            df.loc[buy_mask, "profit_hold"] = -self.fees * 0.5
            
            # For sell signals: profit_sell = expected_profit, others = -fees (penalty)
            df.loc[sell_mask, "profit_sell"] = df_labeled.loc[sell_mask, "expected_profit"].fillna(0.0)
            df.loc[sell_mask, "profit_buy"] = -self.fees
            df.loc[sell_mask, "profit_hold"] = -self.fees * 0.5
            
            # For others: hold is best (all 0)
            # Already initialized to 0.0
            
        else:
            # Original approach: simple future returns
            # Calculate future returns
            df["future_price"] = df[price_col].shift(-self.horizon)
            df["future_return"] = (df["future_price"] - df[price_col]) / df[price_col]
            
            # Buy profit: if price goes up
            df["profit_buy"] = df["future_return"] - self.fees
            
            # Sell profit: if price goes down (short)
            df["profit_sell"] = -df["future_return"] - self.fees
            
            # Hold profit: always 0
            df["profit_hold"] = 0.0
            
            # Fill NaN with 0
            df["profit_buy"] = df["profit_buy"].fillna(0.0).replace([np.inf, -np.inf], 0.0)
            df["profit_sell"] = df["profit_sell"].fillna(0.0).replace([np.inf, -np.inf], 0.0)
            df["profit_hold"] = df["profit_hold"].fillna(0.0)
            
            # Remove helper columns
            df = df.drop(columns=["future_price", "future_return"])
        
        return df[["profit_buy", "profit_sell", "profit_hold"]]
    
    def calculate_sample_weights(
        self,
        profit_targets: pd.DataFrame
    ) -> np.ndarray:
        """Calculate sample weights based on expected profit.
        
        Args:
            profit_targets: DataFrame with profit_buy, profit_sell, profit_hold
        
        Returns:
            Array of sample weights
        """
        # Get maximum profit for each sample
        max_profit = profit_targets.max(axis=1)
        
        # Calculate weights: higher profit = higher weight
        # Use power function to emphasize profitable examples
        weights = np.maximum(0, max_profit) ** self.profit_weight_power
        
        # Normalize weights (mean = 1.0)
        if weights.sum() > 0:
            weights = weights / weights.mean()
        else:
            weights = np.ones(len(weights))
        
        return weights.values
    
    def train(
        self,
        X: pd.DataFrame,
        df: pd.DataFrame,
        validation_split: float = 0.2,
        price_col: str = "close",
        use_extrema_labeling: bool = True,
        volatility_window: int = 30,
        volatility_multiplier: float = 1.5,
        base_threshold: float = 0.01,
        extrema_window: int = 5,
        min_distance: int = 3,
        min_profit_ratio: float = 0.01
    ) -> None:
        """Train model on training data with profit maximization.
        
        Args:
            X: Feature matrix
            df: DataFrame with price data
            validation_split: Fraction for validation
            price_col: Column name for price
            use_extrema_labeling: If True, use extrema-based labeling for training
            volatility_window: Window for volatility calculation
            volatility_multiplier: Multiplier for adaptive threshold
            base_threshold: Base threshold for extrema detection
            extrema_window: Window size for local extrema
            min_distance: Minimum distance between extrema
            min_profit_ratio: Minimum profit ratio for pairs
        """
        # Calculate profit targets
        profit_targets = self.calculate_profit_targets_for_training(
            df,
            price_col=price_col,
            use_extrema_labeling=use_extrema_labeling,
            volatility_window=volatility_window,
            volatility_multiplier=volatility_multiplier,
            base_threshold=base_threshold,
            extrema_window=extrema_window,
            min_distance=min_distance,
            min_profit_ratio=min_profit_ratio
        )
        
        # Align indices
        valid_idx = profit_targets.index.intersection(X.index)
        X_aligned = X.loc[valid_idx]
        profit_targets_aligned = profit_targets.loc[valid_idx]
        
        # Calculate sample weights
        sample_weights = self.calculate_sample_weights(profit_targets_aligned)
        
        # Boost weights for extrema signals significantly (focus on buy)
        buy_mask = profit_targets_aligned["profit_buy"] > 0.01
        sell_mask = profit_targets_aligned["profit_sell"] > 0.01
        sample_weights[buy_mask] *= 10.0  # 10x boost for buy signals (focus on buy match rate)
        sample_weights[sell_mask] *= 3.0  # 3x boost for sell signals
        
        # Normalize weights again
        if sample_weights.sum() > 0:
            sample_weights = sample_weights / sample_weights.mean()
        
        # Print statistics
        buy_signals = (profit_targets_aligned["profit_buy"] > 0.01).sum()
        sell_signals = (profit_targets_aligned["profit_sell"] > 0.01).sum()
        hold_signals = len(profit_targets_aligned) - buy_signals - sell_signals
        
        print(f"Training on {len(X_aligned)} samples")
        print(f"  Buy signals: {buy_signals} ({buy_signals/len(X_aligned)*100:.1f}%)")
        print(f"  Sell signals: {sell_signals} ({sell_signals/len(X_aligned)*100:.1f}%)")
        print(f"  Hold signals: {hold_signals} ({hold_signals/len(X_aligned)*100:.1f}%)")
        print(f"Sample weights: min={sample_weights.min():.3f}, max={sample_weights.max():.3f}, mean={sample_weights.mean():.3f}")
        
        # Check if model supports sample weights
        # For now, we'll pass weights if the model supports it
        # Otherwise, we'll use a weighted sampling approach
        
        # Try to train with weights
        # XGBoost and similar models support sample_weight in fit method
        # We'll pass it through kwargs
        try:
            self.model.train(
                X_aligned,
                profit_targets=profit_targets_aligned,
                validation_split=validation_split,
                sample_weight=sample_weights
            )
        except (TypeError, ValueError) as e:
            # Model doesn't support sample_weight, use weighted sampling
            print(f"Model doesn't support sample_weight ({e}), using weighted sampling...")
            self._train_with_weighted_sampling(
                X_aligned,
                profit_targets_aligned,
                sample_weights,
                validation_split
            )
    
    def _train_with_weighted_sampling(
        self,
        X: pd.DataFrame,
        profit_targets: pd.DataFrame,
        weights: np.ndarray,
        validation_split: float
    ) -> None:
        """Train model using weighted sampling.
        
        Args:
            X: Feature matrix
            profit_targets: Profit targets
            weights: Sample weights
            validation_split: Fraction for validation
        """
        # Normalize weights to probabilities
        weights_normalized = weights / weights.sum()
        
        # Split for validation
        split_idx = int(len(X) * (1 - validation_split))
        
        # Sample training data with weights
        n_samples = int(split_idx * 1.5)  # Oversample to account for weighting
        sampled_indices = np.random.choice(
            split_idx,
            size=n_samples,
            replace=True,
            p=weights_normalized[:split_idx]
        )
        
        X_train = X.iloc[sampled_indices]
        profit_train = profit_targets.iloc[sampled_indices]
        
        X_val = X.iloc[split_idx:]
        profit_val = profit_targets.iloc[split_idx:]
        
        # Train model
        self.model.train(
            X_train,
            profit_targets=profit_train,
            validation_split=0.0  # Already split
        )
        
        print(f"Trained on {len(X_train)} weighted samples")
        print(f"Validation set: {len(X_val)} samples")
