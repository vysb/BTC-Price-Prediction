"""Trading strategy based on model predictions."""

import pandas as pd
import numpy as np
from typing import Literal, Optional
from app.trading.simulator import PaperTradingSimulator


class TradingStrategy:
    """Trading strategy that uses model predictions to make decisions."""
    
    def __init__(
        self,
        profit_threshold: float = 0.003,
        position_size: float = 1.0,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        max_position: float = 1.0,
        min_confidence_diff: float = 0.001,
        fees: float = 0.001
    ):
        """Initialize trading strategy.
        
        Args:
            profit_threshold: Minimum expected profit to take action (default 0.003 = 0.3% to cover fees)
            position_size: Fraction of balance to use per trade (1.0 = 100%)
            stop_loss: Stop loss percentage (None = disabled)
            take_profit: Take profit percentage (None = disabled)
            max_position: Maximum position size as fraction of balance
            min_confidence_diff: Minimum difference between best and second best action (to avoid weak signals)
            fees: Trading fees (used to adjust threshold)
        """
        # Adjust threshold to account for fees (need at least 2x fees to be profitable)
        self.profit_threshold = max(profit_threshold, fees * 2.5)
        self.position_size = position_size
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.max_position = max_position
        self.min_confidence_diff = min_confidence_diff
        self.fees = fees
    
    def decide_action(
        self,
        profit_predictions: pd.DataFrame,
        current_price: float,
        simulator: PaperTradingSimulator,
        time: int
    ) -> Literal["buy", "sell", "hold"]:
        """Decide trading action based on predictions.
        
        Args:
            profit_predictions: DataFrame with profit_buy, profit_sell, profit_hold
            current_price: Current BTC price
            simulator: Trading simulator instance
            time: Current timestamp
        
        Returns:
            Action to take: 'buy', 'sell', or 'hold'
        """
        if len(profit_predictions) == 0:
            return "hold"
        
        # Get predictions for current moment (last row)
        pred = profit_predictions.iloc[-1]
        
        # Get all profits
        profits = {
            "buy": pred["profit_buy"],
            "sell": pred["profit_sell"],
            "hold": pred["profit_hold"]
        }
        
        # Check for NaN values - if any prediction is NaN, hold
        if pd.isna(profits["buy"]) or pd.isna(profits["sell"]) or pd.isna(profits["hold"]):
            return "hold"
        
        # Sort by profit
        sorted_actions = sorted(profits.items(), key=lambda x: x[1], reverse=True)
        best_action_name, best_profit = sorted_actions[0]
        second_best_profit = sorted_actions[1][1] if len(sorted_actions) > 1 else 0
        
        # Check if best_profit is NaN after sorting
        if pd.isna(best_profit):
            return "hold"
        
        # Check if best action meets threshold
        if best_profit < self.profit_threshold:
            return "hold"
        
        # Check confidence: best action should be significantly better than second best
        confidence_diff = best_profit - second_best_profit
        if confidence_diff < self.min_confidence_diff:
            return "hold"
        
        # Additional safety: if best action is only slightly better than hold, don't trade
        if best_action_name != "hold" and best_profit - profits["hold"] < self.min_confidence_diff:
            return "hold"
        
        # Don't trade if predictions are too close to zero (uncertainty)
        if abs(best_profit) < self.profit_threshold * 0.5:
            return "hold"
        
        # Avoid trading if we're already in a position and prediction is weak
        if simulator.position.btc_amount > 0:
            # If we have BTC and prediction says buy, that's contradictory
            if best_action_name == "buy" and best_profit < self.profit_threshold * 1.5:
                return "hold"
        elif simulator.position.usd_amount > 0 and simulator.position.btc_amount == 0:
            # If we have USD and prediction says sell, that's contradictory
            if best_action_name == "sell" and best_profit < self.profit_threshold * 1.5:
                return "hold"
        
        best_action = best_action_name
        
        # Apply stop loss / take profit if position exists
        if simulator.position.btc_amount > 0 and simulator.position.entry_price:
            # Check stop loss
            if self.stop_loss:
                price_change = (current_price - simulator.position.entry_price) / simulator.position.entry_price
                if price_change <= -self.stop_loss:
                    return "sell"
            
            # Check take profit
            if self.take_profit:
                price_change = (current_price - simulator.position.entry_price) / simulator.position.entry_price
                if price_change >= self.take_profit:
                    return "sell"
        
        return best_action
    
    def execute_action(
        self,
        action: Literal["buy", "sell", "hold"],
        current_price: float,
        simulator: PaperTradingSimulator,
        time: int
    ) -> bool:
        """Execute trading action.
        
        Returns:
            True if action was executed, False otherwise
        """
        if action == "buy":
            # Calculate position size
            total_value = simulator.get_total_value(current_price)
            usd_to_spend = min(
                simulator.position.usd_amount * self.position_size,
                total_value * self.max_position - (simulator.position.btc_amount * current_price)
            )
            
            if usd_to_spend > 0:
                return simulator.execute_buy(current_price, time, usd_to_spend)
        
        elif action == "sell":
            # Calculate quantity to sell
            btc_to_sell = min(
                simulator.position.btc_amount * self.position_size,
                simulator.position.btc_amount
            )
            
            if btc_to_sell > 0:
                return simulator.execute_sell(current_price, time, btc_to_sell)
        
        elif action == "hold":
            simulator.execute_hold(current_price, time)
            return True
        
        return False
