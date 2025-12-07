"""Trading strategy based on model predictions."""

import pandas as pd
import numpy as np
from typing import Literal, Optional
from app.trading.simulator import PaperTradingSimulator


class TradingStrategy:
    """Trading strategy that uses model predictions to make decisions."""
    
    def __init__(
        self,
        profit_threshold: float = 0.001,
        position_size: float = 1.0,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        max_position: float = 1.0
    ):
        """Initialize trading strategy.
        
        Args:
            profit_threshold: Minimum expected profit to take action (0.001 = 0.1%)
            position_size: Fraction of balance to use per trade (1.0 = 100%)
            stop_loss: Stop loss percentage (None = disabled)
            take_profit: Take profit percentage (None = disabled)
            max_position: Maximum position size as fraction of balance
        """
        self.profit_threshold = profit_threshold
        self.position_size = position_size
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.max_position = max_position
    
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
        
        # Find best action
        best_profit = max(pred["profit_buy"], pred["profit_sell"], pred["profit_hold"])
        best_action = "hold"
        
        if pred["profit_buy"] == best_profit and best_profit >= self.profit_threshold:
            best_action = "buy"
        elif pred["profit_sell"] == best_profit and best_profit >= self.profit_threshold:
            best_action = "sell"
        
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
