# Логика определения размера позиции

## Текущая реализация

### TradingStrategy (базовая стратегия)

**Для покупки (BUY):**
```python
total_value = simulator.get_total_value(current_price)
usd_to_spend = min(
    simulator.position.usd_amount * self.position_size,  # Процент от USD баланса
    total_value * self.max_position - (simulator.position.btc_amount * current_price)  # Ограничение максимальной позиции
)
```

**Для продажи (SELL):**
```python
btc_to_sell = min(
    simulator.position.btc_amount * self.position_size,  # Процент от BTC баланса
    simulator.position.btc_amount  # Не больше, чем есть
)
```

### SmartTradingStrategy (умная стратегия)

**Для покупки (BUY):**
```python
total_value = simulator.get_total_value(current_price)
usd_to_spend = min(
    simulator.position.usd_amount * self.position_size,  # Процент от USD баланса
    total_value * 0.8  # Максимум 80% от общего баланса
)
```

**Для продажи (SELL):**
```python
btc_to_sell = min(
    simulator.position.btc_amount * self.position_size,  # Процент от BTC баланса
    simulator.position.btc_amount  # Не больше, чем есть
)
```

## Параметры

- **`position_size`** (по умолчанию 0.5 = 50%): Доля баланса, используемая для каждой сделки
  - При покупке: используется `position_size * USD_balance`
  - При продаже: используется `position_size * BTC_balance`

- **`max_position`** (по умолчанию 1.0 = 100%): Максимальный размер позиции относительно общего баланса

## Примеры

### Пример 1: Покупка
- USD баланс: $1000
- BTC баланс: 0 BTC
- `position_size = 0.5` (50%)
- Цена BTC: $50000

**Расчет:**
- `usd_to_spend = $1000 * 0.5 = $500`
- Купится: `$500 / $50000 = 0.01 BTC` (минус комиссия)

### Пример 2: Продажа
- USD баланс: $500
- BTC баланс: 0.01 BTC
- `position_size = 0.5` (50%)
- Цена BTC: $55000

**Расчет:**
- `btc_to_sell = 0.01 * 0.5 = 0.005 BTC`
- Получится: `0.005 * $55000 = $275` (минус комиссия)

## Ограничения

1. **Максимальная позиция**: В SmartTradingStrategy максимальная позиция ограничена 80% от общего баланса
2. **Минимальный размер**: Если рассчитанная сумма меньше комиссии, сделка не выполняется
3. **Доступный баланс**: Нельзя потратить больше, чем есть на балансе

## Улучшения (можно добавить)

1. **Динамический размер позиции** на основе уверенности модели:
   - Высокая уверенность → больший размер позиции
   - Низкая уверенность → меньший размер позиции

2. **Kelly Criterion** для оптимального размера позиции

3. **Риск-менеджмент**: Размер позиции в зависимости от волатильности

4. **Pyramiding**: Постепенное наращивание позиции при подтверждении тренда
