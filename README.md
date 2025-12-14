# BTC Trading Model

Система предсказания курса BTC на основе данных LunarCrush с использованием машинного обучения и paper trading симуляции.

## Описание

Проект реализует модель для предсказания курса BTC и принятия торговых решений (buy/sell/hold) на основе:
- Исторических данных о цене BTC
- Социальных метрик (Twitter, Reddit)
- Сентиментных показателей
- Технических индикаторов

Модель обучается на максимизацию profit, а не на классификацию действий, что позволяет оптимизировать торговую стратегию напрямую.

## Структура проекта

```
lunar-model/
├── app/
│   ├── database.py              # SQLite операции
│   ├── data_loader.py           # Загрузка данных (CSV/JSON)
│   ├── feature_engineering.py   # Создание фич и интерполяция
│   ├── models/                  # Модели ML
│   ├── trading/                 # Торговый симулятор
│   └── training/                # Обучение и оценка
├── scripts/
│   ├── load_initial_data.py     # Начальная загрузка из JSON
│   ├── load_data.py             # Загрузка данных из CSV/JSON
│   ├── check_database.py        # Проверка состояния БД
│   ├── update_data.py           # Обновление данных через API v4
│   ├── train_model.py           # Обучение модели
│   ├── evaluate_trading.py      # Оценка торговли
│   └── ...
├── data/
│   ├── raw/                     # Исходные данные (JSON/CSV)
│   └── database/                # SQLite база
└── docs/
    ├── retraining_guide.md      # Руководство по дообучению
    ├── data_update_guide.md     # Руководство по обновлению данных
    └── position_sizing.md       # Логика размера позиции
```

## Установка

1. Установите зависимости:
```bash
pip install -r requirements.txt
```

2. Загрузите начальные данные:
```bash
python scripts/load_initial_data.py
```

3. Установите API ключ LunarCrush (обязательно для обновления данных):
```bash
# Создайте .env файл
echo "LUNARCRUSH_API_KEY=your_api_key_here" > .env
```

Получите API ключ на [LunarCrush](https://lunarcrush.com/developers/api)

## Использование

### Обучение модели

#### Стандартное обучение

```bash
# Обучение profit-based модели (регрессия)
python scripts/train_model.py \
    --cutoff-time "2021-01-30" \
    --model-type xgboost \
    --target-type profit \
    --save-path models/btc_model.pkl

# Обучение direction-based модели (классификация)
python scripts/train_model.py \
    --cutoff-time "2021-01-30" \
    --model-type xgboost \
    --target-type direction \
    --save-path models/btc_direction_model.pkl

# Обучение ансамбля моделей
python scripts/train_model.py \
    --cutoff-time "2021-01-30" \
    --model-type ensemble \
    --target-type profit

# Доступные типы моделей: xgboost, lightgbm, catboost, random_forest, lstm, ensemble
# Доступные типы целей: profit, direction
```

#### Новая стратегия обучения на локальных экстремумах

Стратегия, которая размечает тестовые данные на локальных минимумах (покупка) и максимумах (продажа) с адаптивным порогом волатильности:

```bash
# Быстрый тест
python scripts/test_extrema_strategy.py

# Полное обучение
python scripts/train_with_extrema_strategy.py \
    --model-type xgboost \
    --save-path models/extrema_model.pkl

# С настройкой параметров
python scripts/train_with_extrema_strategy.py \
    --model-type xgboost \
    --train-ratio 0.7 \
    --deviation 0.1 \
    --volatility-multiplier 1.5 \
    --base-threshold 0.01 \
    --min-profit-ratio 0.01 \
    --save-path models/extrema_model.pkl
```

Подробнее см. [docs/extrema_strategy_guide.md](docs/extrema_strategy_guide.md)

### Оценка торговой стратегии

```bash
# Оптимальная стратегия (протестирована на 5 периодах)
python scripts/evaluate_trading.py \
    --cutoff-time "2021-01-30" \
    --model-type xgboost \
    --target-type profit \
    --use-smart-strategy \
    --profit-threshold 0.015 \
    --min-confidence 0.01 \
    --retrain-frequency 200

# Тестирование direction-based модели
python scripts/evaluate_trading.py \
    --cutoff-time "2021-01-30" \
    --model-type xgboost \
    --target-type direction \
    --use-smart-strategy \
    --profit-threshold 0.015 \
    --min-confidence 0.01

# Сравнение profit vs direction подходов
python scripts/compare_approaches.py \
    --cutoff-time "2021-01-30" \
    --profit-threshold 0.015 \
    --min-confidence 0.01

# Поиск лучшей стратегии для ваших данных
python scripts/find_best_strategy.py
```

**Оптимальные параметры:**
- `profit_threshold`: 0.015 (1.5%)
- `min_confidence`: 0.01 (1%)
- `use-smart-strategy`: True (умная стратегия с trend following)
- `retrain-frequency`: 200 (реже переобучение)

**Результаты тестирования:**
- Средний ROI: 39.48%
- Прибыльных периодов: 4 из 5
- Общий profit: $1974.19 на 5 периодах

**Важно**: 
- Если получаете убытки, см. [docs/troubleshooting.md](docs/troubleshooting.md)
- Рекомендуется сначала запустить анализ: `python scripts/analyze_predictions.py --cutoff-time "2021-01-30"`

### Обновление данных

Проверьте состояние базы данных:
```bash
python scripts/check_database.py
```

Обновите данные с последней записи до сегодня (требуется API ключ):
```bash
python scripts/update_data.py
```

Подробнее см. [docs/data_update_guide.md](docs/data_update_guide.md)

### Визуализация данных

```bash
# График цены с интервалами обучения
python scripts/plot_price.py \
    --cutoff-time "2021-01-30" \
    --output data/price_chart.png

# С указанием диапазона дат
python scripts/plot_price.py \
    --cutoff-time "2021-01-30" \
    --start-time "2020-10-01" \
    --end-time "2021-12-31" \
    --output data/price_chart.png
```

### Тестирование на периодах

```bash
python scripts/test_trading.py \
    --model-type xgboost \
    --initial-balance 1000
```

### Экспорт торговых сигналов

Для интеграции с торговым ботом можно экспортировать все сигналы:

```bash
# Экспорт в JSON и CSV
python scripts/evaluate_trading.py \
    --cutoff-time "2021-01-30" \
    --export-signals both \
    --signals-file data/trading_signals

# Только JSON
python scripts/evaluate_trading.py \
    --cutoff-time "2021-01-30" \
    --export-signals json

# Только CSV
python scripts/evaluate_trading.py \
    --cutoff-time "2021-01-30" \
    --export-signals csv
```

Экспортированные сигналы содержат:
- `timestamp` - время сигнала
- `action` - действие (buy/sell)
- `price` - цена BTC
- `quantity` - количество BTC
- `amount_usd` - сумма в USD
- `fee` - комиссия
- `balance_before` / `balance_after` - баланс до и после сделки

### API для торговых сигналов

Запустите FastAPI сервер для получения сигналов через API:

```bash
python -m app.api
```

Или с uvicorn:

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Доступные endpoints:
- `GET /` - информация об API
- `GET /signals` - все торговые сигналы
- `GET /signals/latest` - последний сигнал
- `GET /signals/buy` - все BUY сигналы
- `GET /signals/sell` - все SELL сигналы

## Модели

- **XGBoost**: Быстрая модель для табличных данных
- **LightGBM**: Альтернатива XGBoost, часто быстрее и эффективнее
- **CatBoost**: Хорош для категориальных фич и автоматической обработки
- **Random Forest**: Для разнообразия и устойчивости к переобучению
- **LSTM**: Рекуррентная нейросеть для временных рядов
- **DirectionModel**: Модель предсказания направления (up/down/hold) с вероятностями
- **Ensemble**: Ансамбль моделей с различными методами комбинирования:
  - Weighted averaging (по умолчанию)
  - Voting (голосование)
  - Stacking (мета-модель)
  - Dynamic weights (веса на основе недавней производительности)
  - Diversity-based selection (выбор моделей с разными ошибками)

## Особенности

### Feature Engineering
- **Расширенные технические индикаторы**: ADX, Stochastic Oscillator, ATR, Williams %R, CCI
- **Статистические фичи**: автокорреляция, skewness, kurtosis, z-score, volatility of volatility
- **Фичи структуры рынка**: support/resistance уровни, price position, trend strength, volume-price divergence
- **Временные фичи**: день недели, час (циклические), расстояние от важных временных точек
- **Социальные метрики**: адаптированы под API v4 (sentiment, social_dominance, contributors_active, interactions)

### Модели и подходы
- **Profit-based обучение**: максимизация прибыли, а не accuracy
- **Direction-based обучение**: предсказание направления с вероятностями и конвертацией в profit estimates
- **Ensemble методы**: weighted, voting, stacking, dynamic weights, diversity-based selection
- **Множество моделей**: XGBoost, LightGBM, CatBoost, Random Forest, LSTM

### Торговые стратегии
- **Smart Strategy**: trend following, risk management, dynamic position sizing
- **Confidence-based trading**: использование вероятностей для принятия решений
- **Adaptive position sizing**: размер позиции на основе уверенности модели

### Инфраструктура
- Инкрементальное дообучение на новых данных
- Защита от data leakage (модель не видит будущие данные)
- Paper trading симуляция с метриками
- Автоматическая генерация отчетов
- **Гибкий интерфейс**: поддержка дат в различных форматах (YYYY-MM-DD, timestamp, и др.)
- **Детальное логирование**: информация о каждой сделке и переобучении
- **Визуализация**: графики цены с интервалами обучения и тестирования
- **API v4 интеграция**: работа с новым LunarCrush API v4 эндпоинтом

## Метрики

- Total Profit / ROI
- Sharpe Ratio
- Max Drawdown
- Win Rate
- Сравнение с Buy & Hold

## Дообучение

См. [docs/retraining_guide.md](docs/retraining_guide.md) для инструкций по дообучению модели на новых данных.

## Результаты тестирования

После тестирования на 5 различных временных периодах:
- **Средний ROI**: 39.48%
- **Прибыльных периодов**: 4 из 5 (80%)
- **Общий Profit**: $1974.19 на 5 периодах
- Модель успешно обучается и делает предсказания
- Инкрементальное дообучение работает корректно

## Проблемные места

1. **Win Rate расчет**: Требует доработки для более точного подсчета
2. **Параметры модели**: Требуют тюнинга для улучшения результатов
3. **Feature selection**: Некоторые фичи могут быть избыточными
4. **Горизонт предсказания**: Адаптивный выбор горизонта может улучшить результаты

## Рекомендации по улучшению

1. Добавить больше технических индикаторов
2. Использовать ансамбль моделей для стабильности
3. Реализовать адаптивный выбор горизонта предсказания
4. Добавить управление рисками (stop-loss, take-profit)
5. Оптимизировать частоту переобучения

## Документация

- [Руководство по обновлению данных](docs/data_update_guide.md)
- [Руководство по дообучению](docs/retraining_guide.md)
- [Логика размера позиции](docs/position_sizing.md)
- [Решение проблем](docs/troubleshooting.md)
- [Стратегия обучения на локальных экстремумах](docs/extrema_strategy_guide.md)

## API v4

Приложение использует LunarCrush API v4:
- Endpoint: `https://lunarcrush.com/api4/public/coins/1/time-series/v2`
- Аутентификация: Bearer token
- Параметры: `bucket=hour&interval=all&start={start}&end={end}`

Подробнее см. [docs/data_update_guide.md](docs/data_update_guide.md)
