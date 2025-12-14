"""Trading signals API for integration with trading bots."""

import pandas as pd
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from app.trading.simulator import PaperTradingSimulator


@dataclass
class TradingSignal:
    """Trading signal for bot integration."""
    timestamp: int
    action: str  # "buy", "sell", "hold"
    price: float
    quantity: float  # BTC quantity
    amount_usd: float  # USD amount
    fee: float
    confidence: Optional[float] = None  # Prediction confidence
    expected_profit: Optional[float] = None  # Expected profit from prediction
    balance_before: Optional[float] = None
    balance_after: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


def get_all_signals(simulator: PaperTradingSimulator) -> List[TradingSignal]:
    """Get all trading signals from simulator.
    
    Args:
        simulator: PaperTradingSimulator instance with executed trades
        
    Returns:
        List of TradingSignal objects
    """
    signals = []
    
    for trade in simulator.trades:
        signal = TradingSignal(
            timestamp=trade.timestamp,
            action=trade.action,
            price=trade.price,
            quantity=trade.quantity,
            amount_usd=trade.quantity * trade.price,
            fee=trade.fee,
            balance_before=trade.balance_before,
            balance_after=trade.balance_after
        )
        signals.append(signal)
    
    return signals


def get_signals_dataframe(simulator: PaperTradingSimulator) -> pd.DataFrame:
    """Get all trading signals as DataFrame.
    
    Args:
        simulator: PaperTradingSimulator instance with executed trades
        
    Returns:
        DataFrame with all trading signals
    """
    signals = get_all_signals(simulator)
    
    if not signals:
        return pd.DataFrame()
    
    data = [signal.to_dict() for signal in signals]
    df = pd.DataFrame(data)
    
    # Add datetime column for convenience
    if 'timestamp' in df.columns:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    
    return df


def export_signals_json(simulator: PaperTradingSimulator, filepath: str) -> None:
    """Export all trading signals to JSON file.
    
    Args:
        simulator: PaperTradingSimulator instance with executed trades
        filepath: Path to save JSON file
    """
    import json
    from pathlib import Path
    
    signals = get_all_signals(simulator)
    data = [signal.to_dict() for signal in signals]
    
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"✅ Exported {len(signals)} trading signals to {filepath}")


def export_signals_csv(simulator: PaperTradingSimulator, filepath: str) -> None:
    """Export all trading signals to CSV file.
    
    Args:
        simulator: PaperTradingSimulator instance with executed trades
        filepath: Path to save CSV file
    """
    from pathlib import Path
    
    df = get_signals_dataframe(simulator)
    
    if df.empty:
        print("⚠️  No signals to export")
        return
    
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
    
    print(f"✅ Exported {len(df)} trading signals to {filepath}")


def print_signals_summary(simulator: PaperTradingSimulator) -> None:
    """Print summary of all trading signals.
    
    Args:
        simulator: PaperTradingSimulator instance with executed trades
    """
    signals = get_all_signals(simulator)
    
    if not signals:
        print("No trading signals generated")
        return
    
    buy_signals = [s for s in signals if s.action == "buy"]
    sell_signals = [s for s in signals if s.action == "sell"]
    
    print(f"\n{'='*70}")
    print(f"📊 TRADING SIGNALS SUMMARY")
    print(f"{'='*70}")
    print(f"Total signals: {len(signals)}")
    print(f"  BUY signals: {len(buy_signals)}")
    print(f"  SELL signals: {len(sell_signals)}")
    print(f"\nAll signals:")
    print(f"{'='*70}")
    
    for i, signal in enumerate(signals, 1):
        from app.utils import format_timestamp
        print(f"\nSignal #{i}: {signal.action.upper()}")
        print(f"  Time: {format_timestamp(signal.timestamp)}")
        print(f"  Price: ${signal.price:.2f}")
        print(f"  Quantity: {signal.quantity:.8f} BTC")
        print(f"  Amount: ${signal.amount_usd:.2f} USD")
        print(f"  Fee: ${signal.fee:.2f}")
        if signal.balance_before and signal.balance_after:
            print(f"  Balance: ${signal.balance_before:.2f} -> ${signal.balance_after:.2f}")
    
    print(f"{'='*70}\n")
