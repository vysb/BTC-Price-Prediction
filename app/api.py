"""FastAPI endpoint for trading signals API."""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from typing import List, Optional
from pydantic import BaseModel
from datetime import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.trading.signals import get_all_signals, TradingSignal
from app.trading.simulator import PaperTradingSimulator

app = FastAPI(title="Lunar Model Trading Signals API", version="1.0.0")


class SignalResponse(BaseModel):
    """Trading signal response model."""
    timestamp: int
    action: str
    price: float
    quantity: float
    amount_usd: float
    fee: float
    confidence: Optional[float] = None
    expected_profit: Optional[float] = None
    balance_before: Optional[float] = None
    balance_after: Optional[float] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "timestamp": 1611954000,
                "action": "buy",
                "price": 32921.81,
                "quantity": 0.02466654,
                "amount_usd": 812.50,
                "fee": 0.81,
                "confidence": 0.02,
                "expected_profit": 0.015,
                "balance_before": 1000.00,
                "balance_after": 999.20
            }
        }


@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "name": "Lunar Model Trading Signals API",
        "version": "1.0.0",
        "endpoints": {
            "/signals": "Get all trading signals from simulator",
            "/signals/latest": "Get latest trading signal",
            "/signals/buy": "Get all BUY signals",
            "/signals/sell": "Get all SELL signals",
            "/health": "Health check"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/signals", response_model=List[SignalResponse])
async def get_signals(simulator: Optional[PaperTradingSimulator] = None):
    """Get all trading signals.
    
    Note: This endpoint requires a simulator instance. 
    In production, you would load this from a saved state or database.
    """
    if simulator is None:
        raise HTTPException(
            status_code=400,
            detail="Simulator instance required. Use /signals/from-file endpoint or provide simulator."
        )
    
    signals = get_all_signals(simulator)
    return [SignalResponse(**signal.to_dict()) for signal in signals]


@app.get("/signals/latest", response_model=SignalResponse)
async def get_latest_signal(simulator: Optional[PaperTradingSimulator] = None):
    """Get the latest trading signal."""
    if simulator is None:
        raise HTTPException(
            status_code=400,
            detail="Simulator instance required."
        )
    
    signals = get_all_signals(simulator)
    if not signals:
        raise HTTPException(status_code=404, detail="No signals found")
    
    latest = signals[-1]
    return SignalResponse(**latest.to_dict())


@app.get("/signals/buy", response_model=List[SignalResponse])
async def get_buy_signals(simulator: Optional[PaperTradingSimulator] = None):
    """Get all BUY signals."""
    if simulator is None:
        raise HTTPException(
            status_code=400,
            detail="Simulator instance required."
        )
    
    signals = get_all_signals(simulator)
    buy_signals = [s for s in signals if s.action == "buy"]
    return [SignalResponse(**signal.to_dict()) for signal in buy_signals]


@app.get("/signals/sell", response_model=List[SignalResponse])
async def get_sell_signals(simulator: Optional[PaperTradingSimulator] = None):
    """Get all SELL signals."""
    if simulator is None:
        raise HTTPException(
            status_code=400,
            detail="Simulator instance required."
        )
    
    signals = get_all_signals(simulator)
    sell_signals = [s for s in signals if s.action == "sell"]
    return [SignalResponse(**signal.to_dict()) for signal in sell_signals]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
