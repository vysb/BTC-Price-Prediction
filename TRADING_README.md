# Trading Strategy Evaluation

## Обзор

Система оценки торговой стратегии для BTC с использованием предсказаний моделей LSTM. Реализована упрощенная симуляция торговли с фиксированной суммой покупки.

## Основные параметры

- **Начальный депозит**: $1000 USD
- **Фиксированная сумма покупки**: $100 USD за сделку
- **Разрешены отрицательные балансы**: Да (можно уходить в долг)
- **Комиссия**: 0.1% за транзакцию

## Использование

### 1. Оценка торговой стратегии

```python
from app.evaluator import evaluate_trading_strategy, print_trading_metrics

trading_results = evaluate_trading_strategy(
    current_prices=current_prices,      # Цены в момент принятия решения
    y_true_prices=future_prices,        # Фактические будущие цены
    y_pred_prices=predicted_prices,     # Предсказанные цены
    y_true_trends=actual_trends,        # Фактические тренды (0/1)
    y_pred_trends=predicted_trends,     # Предсказанные вероятности тренда
    timestamps=timestamps,              # Временные метки (опционально)
    forecast_horizon=24,                # Горизонт прогноза в часах
    min_price_change_pct=1.0,           # Минимальное изменение цены для сигнала (%)
    min_confidence=0.6,                 # Минимальная уверенность для сигнала
    initial_capital=1000.0,             # Начальный капитал
    fixed_trade_amount=100.0,           # Фиксированная сумма покупки
    save_log_path="trading_log.csv"    # Путь для сохранения лога
)

print_trading_metrics(trading_results)
```

### 2. Генерация торговых сигналов

```python
from app.evaluator import generate_trading_signals

buy_signals, sell_signals = generate_trading_signals(
    price_predictions=predicted_prices,
    trend_predictions=predicted_trends,
    current_prices=current_prices,
    min_price_change_pct=1.0,  # Минимум 1% изменения цены
    min_confidence=0.6          # Минимум 60% уверенности
)
```

### 3. Симуляция торговли

```python
from app.evaluator import simulate_trading_simple

trading_results = simulate_trading_simple(
    current_prices=current_prices,    # Цены покупки
    future_prices=future_prices,       # Цены продажи
    buy_signals=buy_signals,
    sell_signals=sell_signals,
    timestamps=timestamps,            # Опционально
    initial_capital=1000.0,
    fixed_trade_amount=100.0,
    transaction_cost=0.001             # 0.1%
)
```

### 4. Сохранение лога

```python
from app.evaluator import save_trading_log

save_trading_log(
    trading_metrics=trading_results,
    output_path="trading_log.csv",
    format="csv"  # или "json"
)
```

## Формат торгового лога

CSV файл содержит следующие колонки:

- `timestamp` - Временная метка сделки
- `time_index` - Индекс в массиве данных
- `type` - Тип сделки: "buy" или "sell"
- `price` - Цена сделки
- `entry_price` - Цена входа (для продажи)
- `entry_time` - Время входа (для продажи)
- `entry_timestamp` - Временная метка входа
- `amount_usd` - Сумма в USD
- `coins` - Количество монет
- `profit` - Прибыль в USD
- `profit_pct` - Прибыль в процентах
- `holding_period` - Период удержания (для продажи)
- `capital_before` - Капитал до сделки
- `capital_after` - Капитал после сделки
- `equity` - Текущий equity
- `positions_count` - Количество открытых позиций

## Визуализация

### Командная строка

```bash
python scripts/visualize_trading_log.py \
    --log models/trading_logs/trading_log_24h.csv \
    --output trading_chart.png \
    --title "Trading Strategy 24h"
```

### Программно

```python
from scripts.visualize_trading_log import visualize_trades
import pandas as pd

prices_df = pd.read_csv("prices.csv")  # Должен содержать 'time' и 'close'
trades_df = pd.read_csv("trading_log.csv")

visualize_trades(
    prices_df=prices_df,
    trades_df=trades_df,
    save_path="chart.png",
    title="Trading Strategy"
)
```

## Метрики оценки

### Финансовые метрики

- **Total Return** - Общая доходность стратегии (%)
- **Sharpe Ratio** - Риск-скорректированная доходность
- **Profit Factor** - Отношение прибылей к убыткам
- **Maximum Drawdown** - Максимальная просадка (%)

### Торговые метрики

- **Win Rate** - Процент прибыльных сделок
- **Average Profit** - Средняя прибыль на сделку
- **Total Trades** - Общее количество сделок

### Метрики точности времени

- **Buy Timing Accuracy** - Точность времени покупки (%)
- **Sell Timing Accuracy** - Точность времени продажи (%)
- **Average Timing Accuracy** - Средняя точность времени (%)

## Хорошие показатели

- ✅ Total Return > 0% - Стратегия прибыльна
- ✅ Win Rate > 50% - Больше прибыльных сделок
- ✅ Sharpe Ratio > 1.0 - Хорошая доходность с учетом риска
- ✅ Profit Factor > 1.5 - Прибыли значительно превышают убытки
- ✅ Timing Accuracy > 60% - Хорошее предсказание времени входа/выхода
- ✅ Max Drawdown < -20% - Приемлемый уровень риска

## Примеры использования

### Тестирование на исторических данных

```bash
python scripts/test_training.py
```

Этот скрипт:
1. Обучает модели (или использует существующие)
2. Оценивает на тестовом наборе
3. Симулирует торговлю для каждого горизонта (1h, 24h, 168h)
4. Сохраняет подробные логи в `models/trading_logs/`

### Быстрое тестирование стратегии

```bash
python scripts/test_trading_strategy.py
```

### Визуализация результатов

```bash
python scripts/visualize_trading_log.py \
    --log models/trading_logs/trading_log_24h.csv \
    --output results/trading_24h.png
```

## Важные замечания

1. **Разные цены для покупки и продажи**:
   - Покупка происходит по `current_prices[i]` (текущая цена)
   - Продажа происходит по `future_prices[i]` (будущая цена через forecast_horizon)

2. **Фиксированная сумма покупки**:
   - Каждая покупка на фиксированную сумму $100 USD
   - Количество монет рассчитывается автоматически

3. **Отрицательные балансы**:
   - Система позволяет уходить в долг
   - Это упрощает тестирование стратегии

4. **Логирование**:
   - Все сделки сохраняются в подробный лог
   - Лог можно визуализировать на графике цены
