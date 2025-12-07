"""Paper trading simulator."""

import pandas as pd
import numpy as np
from typing import Literal, Optional, Dict
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Trade:
    """Represents a single trade."""
    timestamp: int
    action: Literal["buy", "sell"]
    price: float
    quantity: float
    fee: float
    balance_before: float
    balance_after: float


@dataclass
class Position:
    """Represents current position."""
    btc_amount: float = 0.0
    usd_amount: float = 0.0
    entry_price: Optional[float] = None
    entry_time: Optional[int] = None


class PaperTradingSimulator:
    """Simulates paper trading with buy/sell/hold actions."""
    
    def __init__(
        self,
        initial_usd: float = 1000.0,
        initial_btc: float = 0.0,
        fee_rate: float = 0.001,
        slippage: float = 0.0
    ):
        """Initialize simulator.
        
        Args:
            initial_usd: Starting USD balance
            initial_btc: Starting BTC balance
            fee_rate: Trading fee rate (0.001 = 0.1%)
            slippage: Price slippage rate
        """
        self.initial_usd = initial_usd
        self.initial_btc = initial_btc
        self.fee_rate = fee_rate
        self.slippage = slippage
        
        self.position = Position(btc_amount=initial_btc, usd_amount=initial_usd)
        self.trades: list[Trade] = []
        self.balance_history: list[Dict] = []
        self.current_time: Optional[int] = None
    
    def get_total_value(self, current_price: float) -> float:
        """Calculate total portfolio value in USD."""
        return self.position.usd_amount + (self.position.btc_amount * current_price)
    
    def execute_buy(self, price: float, time: int, quantity_usd: Optional[float] = None) -> bool:
        """Execute buy order.
        
        Args:
            price: BTC price
            time: Timestamp
            quantity_usd: USD amount to spend (None = use all available)
        
        Returns:
            True if order executed, False otherwise
        """
        if quantity_usd is None:
            quantity_usd = self.position.usd_amount
        
        if quantity_usd <= 0 or self.position.usd_amount < quantity_usd:
            return False
        
        # Apply slippage
        execution_price = price * (1 + self.slippage)
        
        # Calculate quantity
        btc_quantity = quantity_usd / execution_price
        fee = btc_quantity * self.fee_rate
        
        if btc_quantity - fee <= 0:
            return False
        
        # Execute trade
        balance_before = self.get_total_value(price)
        self.position.usd_amount -= quantity_usd
        self.position.btc_amount += (btc_quantity - fee)
        
        if self.position.entry_price is None:
            self.position.entry_price = execution_price
            self.position.entry_time = time
        
        balance_after = self.get_total_value(price)
        
        # Record trade
        trade = Trade(
            timestamp=time,
            action="buy",
            price=execution_price,
            quantity=btc_quantity - fee,
            fee=fee * execution_price,
            balance_before=balance_before,
            balance_after=balance_after
        )
        self.trades.append(trade)
        
        return True
    
    def execute_sell(self, price: float, time: int, quantity_btc: Optional[float] = None) -> bool:
        """Execute sell order.
        
        Args:
            price: BTC price
            time: Timestamp
            quantity_btc: BTC amount to sell (None = sell all)
        
        Returns:
            True if order executed, False otherwise
        """
        if quantity_btc is None:
            quantity_btc = self.position.btc_amount
        
        if quantity_btc <= 0 or self.position.btc_amount < quantity_btc:
            return False
        
        # Apply slippage
        execution_price = price * (1 - self.slippage)
        
        # Calculate USD received
        usd_received = quantity_btc * execution_price
        fee = usd_received * self.fee_rate
        usd_after_fee = usd_received - fee
        
        if usd_after_fee <= 0:
            return False
        
        # Execute trade
        balance_before = self.get_total_value(price)
        self.position.btc_amount -= quantity_btc
        self.position.usd_amount += usd_after_fee
        
        # Reset entry if all BTC sold
        if self.position.btc_amount <= 0:
            self.position.entry_price = None
            self.position.entry_time = None
        
        balance_after = self.get_total_value(price)
        
        # Record trade
        trade = Trade(
            timestamp=time,
            action="sell",
            price=execution_price,
            quantity=quantity_btc,
            fee=fee,
            balance_before=balance_before,
            balance_after=balance_after
        )
        self.trades.append(trade)
        
        return True
    
    def execute_hold(self, price: float, time: int) -> None:
        """Record hold action (no trade)."""
        pass
    
    def record_balance(self, price: float, time: int) -> None:
        """Record current balance snapshot."""
        self.current_time = time
        self.balance_history.append({
            "time": time,
            "usd": self.position.usd_amount,
            "btc": self.position.btc_amount,
            "total_value": self.get_total_value(price),
            "price": price
        })
    
    def get_metrics(self, final_price: float) -> Dict:
        """Calculate trading metrics.
        
        Args:
            final_price: Final BTC price for calculation
        
        Returns:
            Dictionary with metrics
        """
        if not self.balance_history:
            return {}
        
        final_value = self.get_total_value(final_price)
        initial_value = self.initial_usd + (self.initial_btc * self.balance_history[0]["price"])
        
        total_profit = final_value - initial_value
        roi = (total_profit / initial_value) * 100 if initial_value > 0 else 0
        
        # Calculate returns for Sharpe ratio
        values = [h["total_value"] for h in self.balance_history]
        returns = np.diff(values) / values[:-1]
        
        sharpe_ratio = 0.0
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252)  # Annualized
        
        # Max drawdown
        peak = values[0]
        max_drawdown = 0.0
        for value in values:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak if peak > 0 else 0
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        
        # Win rate (based on trade profit, not balance)
        if self.trades:
            trade_profits = [t.balance_after - t.balance_before for t in self.trades]
            profitable_trades = sum(1 for p in trade_profits if p > 0)
            win_rate = (profitable_trades / len(self.trades) * 100) if self.trades else 0
        else:
            win_rate = 0
        
        # Buy & hold comparison
        buy_hold_value = initial_value * (final_price / self.balance_history[0]["price"])
        buy_hold_profit = buy_hold_value - initial_value
        buy_hold_roi = (buy_hold_profit / initial_value) * 100 if initial_value > 0 else 0
        
        return {
            "initial_value": initial_value,
            "final_value": final_value,
            "total_profit": total_profit,
            "roi": roi,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "total_trades": len(self.trades),
            "win_rate": win_rate,
            "buy_hold_profit": buy_hold_profit,
            "buy_hold_roi": buy_hold_roi,
            "vs_buy_hold": total_profit - buy_hold_profit
        }
    
    def get_trades_df(self) -> pd.DataFrame:
        """Get trades as DataFrame."""
        if not self.trades:
            return pd.DataFrame()
        
        return pd.DataFrame([
            {
                "time": t.timestamp,
                "action": t.action,
                "price": t.price,
                "quantity": t.quantity,
                "fee": t.fee,
                "balance_before": t.balance_before,
                "balance_after": t.balance_after
            }
            for t in self.trades
        ])
    
    def get_balance_df(self) -> pd.DataFrame:
        """Get balance history as DataFrame."""
        if not self.balance_history:
            return pd.DataFrame()
        
        return pd.DataFrame(self.balance_history)
