"""Find best strategy by testing on multiple periods with different parameters."""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data, init_database
from app.feature_engineering_v2 import prepare_features_v2
from app.feature_engineering import get_feature_columns
from app.models.xgboost_model import XGBoostProfitModel
from app.training.incremental_trainer import IncrementalTrainer
from app.trading.simulator import PaperTradingSimulator
from app.trading.smart_strategy import SmartTradingStrategy
from app.utils import format_timestamp


def test_strategy_on_period(
    df_period: pd.DataFrame,
    model_params: dict,
    strategy_params: dict
) -> dict:
    """Test strategy on a single period."""
    if len(df_period) < 1000:
        return None
    
    # 70% training, 30% trading
    cutoff_idx = int(len(df_period) * 0.7)
    
    # Prepare features
    df = prepare_features_v2(df_period.copy(), include_targets=True, horizon=24)
    feature_cols = get_feature_columns(df)
    X_full = df[feature_cols]
    
    # Train model
    model = XGBoostProfitModel(**model_params)
    trainer = IncrementalTrainer(model, horizon=24)
    trainer.train_initial(X_full, df, cutoff_idx)
    
    # Initialize simulator and strategy
    simulator = PaperTradingSimulator(initial_usd=1000.0, fee_rate=0.001)
    strategy = SmartTradingStrategy(**strategy_params)
    
    # Trade
    trading_start = cutoff_idx + 1
    for idx in range(trading_start, len(df)):
        current_price = df.iloc[idx]["close"]
        current_time = df.iloc[idx]["time"]
        
        X_current = X_full.iloc[idx:idx+1]
        
        try:
            profit_pred = model.predict_profit(X_current)
        except:
            continue
        
        action = strategy.decide_action(profit_pred, current_price, simulator, current_time)
        strategy.execute_action(action, current_price, simulator, current_time)
        simulator.record_balance(current_price, current_time)
        
        # Retrain less frequently to avoid overfitting
        if (idx - trading_start) % 200 == 0 and idx < len(df) - 1:
            trainer.retrain(X_full, df, idx, full_retrain=False)
    
    # Metrics
    final_price = df.iloc[-1]["close"]
    metrics = simulator.get_metrics(final_price)
    
    return metrics


def find_best_strategy():
    """Find best strategy by testing multiple parameter combinations."""
    init_database()
    df = get_data()
    df = df.sort_values("time").reset_index(drop=True)
    
    # Split into 5 periods with overlap to ensure enough data
    n_periods = 5
    total_samples = len(df)
    samples_per_period = total_samples // n_periods
    
    periods = []
    for i in range(n_periods):
        start_idx = i * samples_per_period
        end_idx = min((i + 1) * samples_per_period, total_samples)
        period_df = df.iloc[start_idx:end_idx].copy()
        if len(period_df) >= 1000:
            periods.append(period_df)
            print(f"Period {i+1}: {format_timestamp(period_df['time'].min())} to {format_timestamp(period_df['time'].max())}, {len(period_df)} samples")
    
    print(f"Testing on {len(periods)} periods\n")
    
    # Test different parameter combinations - focus on conservative approaches
    param_combinations = [
        {"profit_threshold": 0.02, "min_confidence": 0.015, "position_size": 0.4},  # Very conservative
        {"profit_threshold": 0.018, "min_confidence": 0.012, "position_size": 0.5},  # Conservative
        {"profit_threshold": 0.015, "min_confidence": 0.01, "position_size": 0.5},   # Moderate
    ]
    
    model_params = {"n_estimators": 150, "max_depth": 5}
    
    all_results = []
    
    for params in param_combinations:
        print(f"\n{'='*80}")
        print(f"Testing params: {params}")
        print(f"{'='*80}")
        
        period_results = []
        
        for i, period_df in enumerate(periods, 1):
            print(f"\nPeriod {i}/{len(periods)}: {len(period_df)} samples")
            
            try:
                metrics = test_strategy_on_period(period_df, model_params, params)
                if metrics:
                    period_results.append(metrics)
                    print(f"  ROI: {metrics['roi']:.2f}%, Profit: ${metrics['total_profit']:.2f}, "
                          f"Trades: {metrics['total_trades']}, vs BH: ${metrics['vs_buy_hold']:.2f}")
            except Exception as e:
                print(f"  Error: {e}")
                continue
        
        if period_results:
            profitable = sum(1 for r in period_results if r["total_profit"] > 0)
            avg_roi = sum(r["roi"] for r in period_results) / len(period_results)
            total_profit = sum(r["total_profit"] for r in period_results)
            total_vs_bh = sum(r["vs_buy_hold"] for r in period_results)
            avg_trades = sum(r["total_trades"] for r in period_results) / len(period_results)
            
            all_results.append({
                "params": params,
                "profitable_periods": profitable,
                "total_periods": len(period_results),
                "avg_roi": avg_roi,
                "total_profit": total_profit,
                "total_vs_bh": total_vs_bh,
                "avg_trades": avg_trades,
                "period_results": period_results
            })
            
            print(f"\nSummary for {params}:")
            print(f"  Profitable: {profitable}/{len(period_results)}")
            print(f"  Avg ROI: {avg_roi:.2f}%")
            print(f"  Total Profit: ${total_profit:.2f}")
            print(f"  Total vs BH: ${total_vs_bh:.2f}")
            print(f"  Avg Trades: {avg_trades:.0f}")
    
    # Final summary
    if all_results:
        print(f"\n{'='*80}")
        print("FINAL SUMMARY - ALL PARAMETER COMBINATIONS")
        print(f"{'='*80}\n")
        
        # Sort by total profit
        all_results.sort(key=lambda x: x["total_profit"], reverse=True)
        
        print("Ranked by Total Profit:")
        for i, r in enumerate(all_results, 1):
            print(f"{i}. Params {r['params']}:")
            print(f"   Profit: ${r['total_profit']:.2f}, Avg ROI: {r['avg_roi']:.2f}%, "
                  f"vs BH: ${r['total_vs_bh']:.2f}, Profitable: {r['profitable_periods']}/{r['total_periods']}, "
                  f"Avg Trades: {r['avg_trades']:.0f}")
        
        best = all_results[0]
        print(f"\n{'='*80}")
        print("BEST STRATEGY")
        print(f"{'='*80}")
        print(f"Parameters: {best['params']}")
        print(f"Total Profit: ${best['total_profit']:.2f}")
        print(f"Average ROI: {best['avg_roi']:.2f}%")
        print(f"vs Buy&Hold: ${best['total_vs_bh']:.2f}")
        print(f"Profitable periods: {best['profitable_periods']}/{best['total_periods']}")
        print(f"Average trades per period: {best['avg_trades']:.0f}")
        
        print("\nPeriod-by-period results:")
        for i, pr in enumerate(best['period_results'], 1):
            print(f"  Period {i}: ROI={pr['roi']:.2f}%, Profit=${pr['total_profit']:.2f}, "
                  f"Trades={pr['total_trades']}, vs BH=${pr['vs_buy_hold']:.2f}")
        
        return best
    
    return None


if __name__ == "__main__":
    find_best_strategy()
