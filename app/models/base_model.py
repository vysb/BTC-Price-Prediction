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
    
    def predict_action(
        self,
        X: pd.DataFrame,
        min_profit_threshold: float = 0.01,
        use_adaptive_threshold: bool = True,
        use_context_checks: bool = True,
        percentile_threshold: float = 75.0
    ) -> np.ndarray:
        """Predict best action based on expected profit with improved thresholds.
        
        Args:
            X: Feature matrix
            min_profit_threshold: Minimum profit threshold to take action (default: 0.01 = 1%)
            use_adaptive_threshold: Use adaptive threshold based on prediction distribution
            use_context_checks: Use context-based checks (extrema features)
            percentile_threshold: Percentile for adaptive threshold (default: 75th percentile)
        
        Returns:
            Array of actions: 'buy', 'sell', or 'hold'
        """
        profit_pred = self.predict_profit(X)
        
        # Find best action for each sample
        best_actions = profit_pred.idxmax(axis=1).str.replace("profit_", "")
        best_profits = profit_pred.max(axis=1)
        
        # Calculate adaptive threshold if enabled
        if use_adaptive_threshold:
            # Use percentile of positive predictions as threshold
            positive_profits = best_profits[best_profits > 0]
            if len(positive_profits) > 0:
                # Use higher percentile for stricter filtering
                adaptive_threshold = np.percentile(positive_profits, percentile_threshold)
                # Also consider buy and sell separately
                buy_profits = profit_pred["profit_buy"][profit_pred["profit_buy"] > 0]
                sell_profits = profit_pred["profit_sell"][profit_pred["profit_sell"] > 0]
                
                if len(buy_profits) > 0:
                    buy_threshold = np.percentile(buy_profits, percentile_threshold)
                else:
                    buy_threshold = adaptive_threshold
                
                if len(sell_profits) > 0:
                    sell_threshold = np.percentile(sell_profits, percentile_threshold)
                else:
                    sell_threshold = adaptive_threshold
                
                # Use the higher of min_profit_threshold or adaptive_threshold
                effective_threshold = max(min_profit_threshold, adaptive_threshold)
            else:
                effective_threshold = min_profit_threshold
                buy_threshold = effective_threshold
                sell_threshold = effective_threshold
        else:
            effective_threshold = min_profit_threshold
            buy_threshold = effective_threshold
            sell_threshold = effective_threshold
        
        # Initial actions based on profit threshold (separate for buy/sell)
        actions = np.full(len(best_actions), "hold", dtype=object)
        
        # Buy signals: require profit_buy > buy_threshold AND profit_buy > profit_hold
        buy_mask = (profit_pred["profit_buy"] >= buy_threshold) & \
                   (profit_pred["profit_buy"] > profit_pred["profit_hold"])
        actions[buy_mask] = "buy"
        
        # Sell signals: require profit_sell > sell_threshold AND profit_sell > profit_hold
        sell_mask = (profit_pred["profit_sell"] >= sell_threshold) & \
                    (profit_pred["profit_sell"] > profit_pred["profit_hold"])
        actions[sell_mask] = "sell"
        
        # If both buy and sell are true, choose the one with higher profit
        both_mask = buy_mask & sell_mask
        if both_mask.any():
            buy_profits = profit_pred.loc[both_mask, "profit_buy"]
            sell_profits = profit_pred.loc[both_mask, "profit_sell"]
            # Keep the one with higher profit
            actions[both_mask] = np.where(
                buy_profits.values > sell_profits.values,
                "buy",
                "sell"
            )
        
        # Apply context-based checks if enabled
        if use_context_checks:
            actions = self._apply_context_checks(
                X, profit_pred, actions, best_profits
            )
        
        return actions
    
    def _apply_context_checks(
        self,
        X: pd.DataFrame,
        profit_pred: pd.DataFrame,
        actions: np.ndarray,
        best_profits: pd.Series
    ) -> np.ndarray:
        """Apply context-based checks to filter actions.
        
        Args:
            X: Feature matrix
            profit_pred: Profit predictions
            actions: Initial actions
            best_profits: Best profit values
        
        Returns:
            Filtered actions array
        """
        filtered_actions = actions.copy()
        
        # Check for extrema-related features
        extrema_features = {
            "is_near_min": "buy",
            "is_near_max": "sell",
            "is_oversold": "buy",
            "is_overbought": "sell",
            "dist_to_min": "buy",  # Lower distance = better for buy
            "dist_to_max": "sell"  # Lower distance = better for sell
        }
        
        for feature_name, expected_action in extrema_features.items():
            if feature_name in X.columns:
                feature_values = X[feature_name].values
                
                if feature_name in ["is_near_min", "is_near_max", "is_oversold", "is_overbought"]:
                    # Binary features: require feature to be 1 for action
                    if expected_action == "buy":
                        # Only allow buy if feature indicates buy signal
                        buy_mask = (actions == "buy") & (feature_values == 1)
                        # Convert non-matching buys to hold
                        filtered_actions[(actions == "buy") & ~buy_mask] = "hold"
                    elif expected_action == "sell":
                        # Only allow sell if feature indicates sell signal
                        sell_mask = (actions == "sell") & (feature_values == 1)
                        # Convert non-matching sells to hold
                        filtered_actions[(actions == "sell") & ~sell_mask] = "hold"
                
                elif feature_name.startswith("dist_to_"):
                    # Distance features: lower distance is better
                    if expected_action == "buy":
                        # For buy: prefer lower distance to min
                        # Filter out buys that are far from minima
                        median_dist = np.median(feature_values[feature_values > 0])
                        if median_dist > 0:
                            buy_mask = (actions == "buy") & (feature_values <= median_dist * 1.5)
                            filtered_actions[(actions == "buy") & ~buy_mask] = "hold"
                    elif expected_action == "sell":
                        # For sell: prefer lower distance to max
                        median_dist = np.median(feature_values[feature_values > 0])
                        if median_dist > 0:
                            sell_mask = (actions == "sell") & (feature_values <= median_dist * 1.5)
                            filtered_actions[(actions == "sell") & ~sell_mask] = "hold"
        
        # Additional checks: score-based filtering (softer than hard requirements)
        # Buy: score based on multiple extrema indicators
        buy_scores = np.zeros(len(filtered_actions))
        if "is_near_min" in X.columns:
            buy_scores += X["is_near_min"].values * 2.0  # Strong signal
        if "is_oversold" in X.columns:
            buy_scores += X["is_oversold"].values * 1.5
        if "dist_to_min" in X.columns:
            # Inverse distance (closer = higher score)
            median_dist = np.median(X["dist_to_min"][X["dist_to_min"] > 0].values)
            if median_dist > 0:
                dist_scores = np.maximum(0, 1.0 - X["dist_to_min"].values / (median_dist * 3))
                buy_scores += dist_scores
        if "is_at_rolling_min_14" in X.columns:
            buy_scores += X["is_at_rolling_min_14"].values * 1.0
        if "is_at_rolling_min_30" in X.columns:
            buy_scores += X["is_at_rolling_min_30"].values * 0.5
        if "oversold_score" in X.columns:
            buy_scores += X["oversold_score"].values * 0.3
        
        # Combined filtering: use both profit and context score
        buy_mask = filtered_actions == "buy"
        if buy_mask.sum() > 0:
            # Combine profit prediction with context score
            buy_indices = np.where(buy_mask)[0]
            buy_profit_scores = profit_pred.iloc[buy_indices]["profit_buy"].values
            buy_context_scores = buy_scores[buy_indices]
            
            # Normalize both to 0-1 range
            if buy_profit_scores.max() > buy_profit_scores.min():
                buy_profit_norm = (buy_profit_scores - buy_profit_scores.min()) / (buy_profit_scores.max() - buy_profit_scores.min())
            else:
                buy_profit_norm = np.ones_like(buy_profit_scores)
            
            if buy_context_scores.max() > buy_context_scores.min():
                buy_context_norm = (buy_context_scores - buy_context_scores.min()) / (buy_context_scores.max() - buy_context_scores.min())
            else:
                buy_context_norm = np.ones_like(buy_context_scores)
            
            # Combined score: 20% profit, 80% context (extreme focus on extrema context)
            buy_combined_scores = 0.2 * buy_profit_norm + 0.8 * buy_context_norm
            
            # Stage 1: Distance-based scoring (stronger emphasis on close signals)
            if "dist_to_min" in X.columns:
                dist_values = X["dist_to_min"].values[buy_indices]
                median_dist = np.median(X["dist_to_min"][X["dist_to_min"] > 0].values)
                if median_dist > 0:
                    # Strong boost for very close (within 0.8x median)
                    very_close = dist_values <= median_dist * 0.8
                    close = (dist_values > median_dist * 0.8) & (dist_values <= median_dist * 1.5)
                    far = dist_values > median_dist * 1.5
                    buy_combined_scores[very_close] *= 1.4  # Strong boost
                    buy_combined_scores[close] *= 1.0  # No change
                    buy_combined_scores[far] *= 0.4  # Strong penalty
            
            # Boost for multiple extrema indicators (softer requirement)
            extrema_indicators_count = np.zeros(len(buy_indices))
            
            if "is_near_min" in X.columns:
                extrema_indicators_count += X["is_near_min"].values[buy_indices] * 2.0  # Strong signal
            if "is_oversold" in X.columns:
                extrema_indicators_count += X["is_oversold"].values[buy_indices] * 1.5
            if "is_at_rolling_min_14" in X.columns:
                extrema_indicators_count += X["is_at_rolling_min_14"].values[buy_indices] * 1.0
            if "is_at_rolling_min_30" in X.columns:
                extrema_indicators_count += X["is_at_rolling_min_30"].values[buy_indices] * 0.5
            
            # Stage 2: Boost for strong indicators (softer - don't filter completely)
            # Boost based on indicator count and context
            indicator_boost = 1.0 + (extrema_indicators_count / 4.0)  # Max 1.75x
            context_boost = 1.0 + np.minimum(buy_context_scores / 5.0, 0.5)  # Max 1.5x
            buy_combined_scores *= indicator_boost * context_boost
            
            # Stage 3: Keep top 25% by combined score (stricter for precision)
            valid_scores = buy_combined_scores[buy_combined_scores > 0]
            if len(valid_scores) > 0:
                buy_threshold = np.percentile(valid_scores, 75)  # Top 25%
            else:
                buy_threshold = 0.0
            # Filter using original indices
            buy_filter_mask = buy_combined_scores < buy_threshold
            filtered_buy_indices = buy_indices[buy_filter_mask]
            filtered_actions[filtered_buy_indices] = "hold"
        
        # Sell: score based on multiple extrema indicators
        sell_scores = np.zeros(len(filtered_actions))
        if "is_near_max" in X.columns:
            sell_scores += X["is_near_max"].values * 2.0  # Strong signal
        if "is_overbought" in X.columns:
            sell_scores += X["is_overbought"].values * 1.5
        if "dist_to_max" in X.columns:
            # Inverse distance (closer = higher score)
            median_dist = np.median(X["dist_to_max"][X["dist_to_max"] > 0].values)
            if median_dist > 0:
                dist_scores = np.maximum(0, 1.0 - X["dist_to_max"].values / (median_dist * 3))
                sell_scores += dist_scores
        if "is_at_rolling_max_14" in X.columns:
            sell_scores += X["is_at_rolling_max_14"].values * 1.0
        if "is_at_rolling_max_30" in X.columns:
            sell_scores += X["is_at_rolling_max_30"].values * 0.5
        if "overbought_score" in X.columns:
            sell_scores += X["overbought_score"].values * 0.3
        
        # Combined filtering: use both profit and context score
        sell_mask = filtered_actions == "sell"
        if sell_mask.sum() > 0:
            # Combine profit prediction with context score
            sell_indices = np.where(sell_mask)[0]
            sell_profit_scores = profit_pred.iloc[sell_indices]["profit_sell"].values
            sell_context_scores = sell_scores[sell_indices]
            
            # Normalize both to 0-1 range
            if sell_profit_scores.max() > sell_profit_scores.min():
                sell_profit_norm = (sell_profit_scores - sell_profit_scores.min()) / (sell_profit_scores.max() - sell_profit_scores.min())
            else:
                sell_profit_norm = np.ones_like(sell_profit_scores)
            
            if sell_context_scores.max() > sell_context_scores.min():
                sell_context_norm = (sell_context_scores - sell_context_scores.min()) / (sell_context_scores.max() - sell_context_scores.min())
            else:
                sell_context_norm = np.ones_like(sell_context_scores)
            
            # Combined score: 50% profit, 50% context (more weight on context)
            sell_combined_scores = 0.5 * sell_profit_norm + 0.5 * sell_context_norm
            
            # Boost score if very close to extrema
            if "dist_to_max" in X.columns:
                dist_values = X["dist_to_max"].values[sell_indices]
                median_dist = np.median(X["dist_to_max"][X["dist_to_max"] > 0].values)
                if median_dist > 0:
                    # Boost score for close signals (within 2x median)
                    close_boost = np.where(dist_values <= median_dist * 2.0, 1.2, 1.0)
                    sell_combined_scores *= close_boost
            
            # Keep top 35% by combined score
            sell_threshold = np.percentile(sell_combined_scores, 65) if len(sell_combined_scores) > 0 else 0.0
            # Filter using original indices
            sell_filter_mask = sell_combined_scores < sell_threshold
            filtered_sell_indices = sell_indices[sell_filter_mask]
            filtered_actions[filtered_sell_indices] = "hold"
        
        return filtered_actions
    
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
