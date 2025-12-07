"""Smarter trading strategy with trend following and risk management."""

import pandas as pd
import numpy as np
from typing import Literal, Optional
import pandas as pd
from app.trading.simulator import PaperTradingSimulator


class SmartTradingStrategy:
    """Improved trading strategy with trend following and better risk management."""
    
    def __init__(
        self,
        profit_threshold: float = 0.015,
        min_confidence: float = 0.01,
        fees: float = 0.001,
        position_size: float = 0.5,
        trend_lookback: int = 7,
        max_consecutive_losses: int = 3
    ):
        """Initialize smart trading strategy."""
        self.profit_threshold = profit_threshold
        self.min_confidence = min_confidence
        self.fees = fees
        self.position_size = position_size
        self.trend_lookback = trend_lookback
        self.max_consecutive_losses = max_consecutive_losses
        
        self.consecutive_losses = 0
        self.last_trade_profit = 0
        self.price_history = []
    
    def _calculate_trend(self, prices: list) -> float:
        """Calculate trend strength from recent prices."""
        if len(prices) < self.trend_lookback:
            return 0.0
        
        recent = prices[-self.trend_lookback:]
        if len(recent) < 2:
            return 0.0
        
        # Simple linear trend
        x = np.arange(len(recent))
        y = np.array(recent)
        
        if np.std(y) == 0:
            return 0.0
        
        # Normalize
        y_norm = (y - np.mean(y)) / (np.std(y) + 1e-8)
        
        # Calculate slope
        slope = np.polyfit(x, y_norm, 1)[0]
        
        return slope
    
    def decide_action(
        self,
        profit_predictions: pd.DataFrame,
        current_price: float,
        simulator: PaperTradingSimulator,
        time: int
    ) -> Literal["buy", "sell", "hold"]:
        """Decide trading action with trend following.
        
        Supports both profit predictions and direction predictions (with probabilities).
        """
        if len(profit_predictions) == 0:
            return "hold"
        
        # Update price history
        self.price_history.append(current_price)
        if len(self.price_history) > 50:
            self.price_history.pop(0)
        
        # Get predictions
        pred = profit_predictions.iloc[-1]
        
        # Check if this is direction-based prediction (has probabilities)
        is_direction_model = "prob_up" in pred.index or "prob_up" in pred
        
        if is_direction_model:
            # Use direction probabilities
            prob_up = pred.get("prob_up", 0.0) if hasattr(pred, "get") else pred.get("prob_up", 0.0) if "prob_up" in pred else 0.0
            prob_down = pred.get("prob_down", 0.0) if hasattr(pred, "get") else pred.get("prob_down", 0.0) if "prob_down" in pred else 0.0
            prob_hold = pred.get("prob_hold", 0.0) if hasattr(pred, "get") else pred.get("prob_hold", 0.0) if "prob_hold" in pred else 0.0
            confidence = pred.get("confidence", 0.0) if hasattr(pred, "get") else pred.get("confidence", 0.0) if "confidence" in pred else max(prob_up, prob_down)
            
            # Check for NaN
            if pd.isna(prob_up) or pd.isna(prob_down) or pd.isna(prob_hold):
                return "hold"
            
            # Use profit predictions if available, otherwise use probabilities
            if "profit_buy" in pred.index or "profit_buy" in pred:
                profits = {
                    "buy": pred.get("profit_buy", 0.0) if hasattr(pred, "get") else pred.get("profit_buy", 0.0) if "profit_buy" in pred else 0.0,
                    "sell": pred.get("profit_sell", 0.0) if hasattr(pred, "get") else pred.get("profit_sell", 0.0) if "profit_sell" in pred else 0.0,
                    "hold": pred.get("profit_hold", 0.0) if hasattr(pred, "get") else pred.get("profit_hold", 0.0) if "profit_hold" in pred else 0.0
                }
            else:
                # Convert probabilities to profit estimates
                # Use confidence as a multiplier for expected profit
                expected_move = self.profit_threshold * 2  # Assume 2x threshold as expected move
                profits = {
                    "buy": prob_up * expected_move - prob_down * expected_move - self.fees,
                    "sell": prob_down * expected_move - prob_up * expected_move - self.fees,
                    "hold": 0.0
                }
            
            # Use confidence threshold for direction models
            min_confidence_prob = 0.6  # Minimum probability to take action
            if confidence < min_confidence_prob:
                return "hold"
        else:
            # Standard profit-based predictions
            profits = {
                "buy": pred["profit_buy"],
                "sell": pred["profit_sell"],
                "hold": pred["profit_hold"]
            }
            
            # Check for NaN values
            if pd.isna(profits["buy"]) or pd.isna(profits["sell"]) or pd.isna(profits["hold"]):
                return "hold"
        
        # Sort by profit
        sorted_actions = sorted(profits.items(), key=lambda x: x[1], reverse=True)
        best_action, best_profit = sorted_actions[0]
        second_best_profit = sorted_actions[1][1] if len(sorted_actions) > 1 else 0
        
        # Check if best_profit is NaN after sorting
        if pd.isna(best_profit):
            return "hold"
        
        # Basic checks - stricter thresholds
        if best_profit < self.profit_threshold:
            return "hold"
        
        confidence_diff = best_profit - second_best_profit
        if confidence_diff < self.min_confidence:
            return "hold"
        
        # Additional filter: best action must be significantly better than hold
        if best_action != "hold":
            hold_profit = profits["hold"]
            if best_profit - hold_profit < self.min_confidence:
                return "hold"
        
        # Filter out weak signals
        if abs(best_profit) < self.profit_threshold * 0.7:
            return "hold"
        
        # Risk management: reduce trading after losses
        if self.consecutive_losses >= self.max_consecutive_losses:
            # Only trade if very confident
            if best_profit < self.profit_threshold * 2:
                return "hold"
        
        # Trend following: align with trend
        trend = self._calculate_trend(self.price_history)
        
        if best_action == "buy":
            # Prefer buy in uptrend
            if trend < -0.1:  # Strong downtrend
                if best_profit < self.profit_threshold * 1.5:
                    return "hold"
        
        elif best_action == "sell":
            # Prefer sell in downtrend
            if trend > 0.1:  # Strong uptrend
                if best_profit < self.profit_threshold * 1.5:
                    return "hold"
        
        # Avoid contradictory positions
        if simulator.position.btc_amount > 0 and best_action == "buy":
            if best_profit < self.profit_threshold * 2:
                return "hold"
        
        if simulator.position.btc_amount == 0 and simulator.position.usd_amount > 0 and best_action == "sell":
            if best_profit < self.profit_threshold * 2:
                return "hold"
        
        return best_action
    
    def _calculate_position_size(
        self,
        base_size: float,
        confidence: float,
        profit_prediction: float
    ) -> float:
        """Calculate dynamic position size based on confidence and profit prediction.
        
        Args:
            base_size: Base position size (from config)
            confidence: Confidence in prediction (difference between best and second best)
            profit_prediction: Expected profit from best action
            
        Returns:
            Adjusted position size (0.0 to 1.0)
        """
        # Base size
        size = base_size
        
        # Adjust based on confidence (higher confidence = larger position)
        # Confidence multiplier: 0.5x to 1.5x
        confidence_multiplier = 0.5 + (confidence / self.min_confidence) * 0.5
        confidence_multiplier = min(1.5, max(0.5, confidence_multiplier))
        
        # Adjust based on expected profit (higher profit = larger position, but capped)
        # Profit multiplier: 0.8x to 1.2x
        if profit_prediction > self.profit_threshold * 2:
            profit_multiplier = 1.2
        elif profit_prediction > self.profit_threshold * 1.5:
            profit_multiplier = 1.1
        else:
            profit_multiplier = 1.0
        
        # Reduce size after consecutive losses
        if self.consecutive_losses > 0:
            loss_multiplier = max(0.3, 1.0 - (self.consecutive_losses * 0.2))
        else:
            loss_multiplier = 1.0
        
        # Final size
        final_size = size * confidence_multiplier * profit_multiplier * loss_multiplier
        return min(1.0, max(0.1, final_size))  # Clamp between 10% and 100%
    
    def execute_action(
        self,
        action: Literal["buy", "sell", "hold"],
        current_price: float,
        simulator: PaperTradingSimulator,
        time: int,
        profit_predictions: Optional[pd.DataFrame] = None
    ) -> bool:
        """Execute action and track performance."""
        balance_before = simulator.get_total_value(current_price)
        
        # Calculate dynamic position size if predictions available
        dynamic_size = self.position_size
        if profit_predictions is not None and len(profit_predictions) > 0:
            pred = profit_predictions.iloc[-1]
            
            # Check if direction model (has probabilities)
            is_direction_model = "prob_up" in pred.index or "prob_up" in pred
            
            if is_direction_model:
                # Use confidence from direction model
                confidence = pred.get("confidence", 0.0) if hasattr(pred, "get") else pred.get("confidence", 0.0) if "confidence" in pred else 0.0
                if pd.isna(confidence):
                    confidence = 0.0
                
                # Get best profit for sizing
                best_profit = max(
                    pred.get("profit_buy", 0.0) if hasattr(pred, "get") else pred.get("profit_buy", 0.0) if "profit_buy" in pred else 0.0,
                    pred.get("profit_sell", 0.0) if hasattr(pred, "get") else pred.get("profit_sell", 0.0) if "profit_sell" in pred else 0.0
                )
                
                # For direction models, use confidence as the main factor
                # Scale confidence to match min_confidence scale
                confidence_scaled = confidence * self.profit_threshold * 2
            else:
                # Standard profit-based
                profits = [pred["profit_buy"], pred["profit_sell"], pred["profit_hold"]]
                profits_sorted = sorted(profits, reverse=True)
                best_profit = profits_sorted[0]
                second_best = profits_sorted[1] if len(profits_sorted) > 1 else 0
                confidence_scaled = best_profit - second_best
            
            dynamic_size = self._calculate_position_size(
                self.position_size,
                confidence_scaled,
                best_profit
            )
        
        if action == "buy":
            total_value = simulator.get_total_value(current_price)
            usd_to_spend = min(
                simulator.position.usd_amount * dynamic_size,
                total_value * 0.8  # Max 80% position
            )
            
            if usd_to_spend > 0:
                executed = simulator.execute_buy(current_price, time, usd_to_spend)
                if executed:
                    self._update_performance(balance_before, simulator.get_total_value(current_price))
                return executed
        
        elif action == "sell":
            btc_to_sell = min(
                simulator.position.btc_amount * dynamic_size,
                simulator.position.btc_amount
            )
            
            if btc_to_sell > 0:
                executed = simulator.execute_sell(current_price, time, btc_to_sell)
                if executed:
                    self._update_performance(balance_before, simulator.get_total_value(current_price))
                return executed
        
        elif action == "hold":
            simulator.execute_hold(current_price, time)
            return True
        
        return False
    
    def _update_performance(self, balance_before: float, balance_after: float):
        """Update performance tracking."""
        profit = balance_after - balance_before
        self.last_trade_profit = profit
        
        if profit < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
