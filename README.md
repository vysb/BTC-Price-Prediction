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
│   ├── data_loader.py           # Загрузка CSV в БД
│   ├── feature_engineering.py   # Создание фич и интерполяция
│   ├── models/                  # Модели ML
│   ├── trading/                 # Торговый симулятор
│   └── training/                # Обучение и оценка
├── scripts/
│   ├── load_data.py             # Загрузка данных из CSV
│   ├── check_database.py        # Проверка состояния БД
│   ├── update_data.py           # Обновление данных через API
│   ├── train_model.py           # Обучение модели
│   ├── evaluate_trading.py      # Оценка торговли
│   ├── test_trading.py           # Тестирование на периодах
│   └── generate_report.py       # Генерация отчетов
├── data/
│   ├── raw/                     # Исходные CSV
│   └── database/                # SQLite база
└── docs/
    ├── retraining_guide.md      # Руководство по дообучению
    └── data_update_guide.md     # Руководство по обновлению данных
```

## Установка

1. Установите зависимости:
```bash
pip install -r requirements.txt
```

2. Загрузите данные:
```bash
python scripts/load_data.py
```

3. (Опционально) Установите API ключ LunarCrush для обновления данных:
```bash
export LUNARCRUSH_API_KEY=your_api_key_here
```

## Использование

### Обучение модели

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

**Оптимальные параметры** (см. [BEST_STRATEGY.md](BEST_STRATEGY.md)):
- `profit_threshold`: 0.015 (1.5%)
- `min_confidence`: 0.01 (1%)
- `use-smart-strategy`: True (умная стратегия с trend following)
- `retrain-frequency`: 200 (реже переобучение)

**Результаты тестирования**:
- Средний ROI: 39.48%
- Прибыльных периодов: 4 из 5
- Общий profit: $1974.19 на 5 периодах

**Важно**: 
- Если получаете убытки, см. [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- Рекомендуется сначала запустить анализ: `python scripts/analyze_predictions.py --cutoff-time "2021-01-30"`

### Обновление данных

Проверьте состояние базы данных:
```bash
python scripts/check_database.py
```

Обновите данные с последней записи до сегодня (требуется API ключ):
```bash
# Установите переменную окружения
export LUNARCRUSH_API_KEY=your_api_key_here

# Обновите данные
python scripts/update_data.py
```

Подробнее см. [docs/data_update_guide.md](docs/data_update_guide.md)

Скрипт выводит детальную информацию о:
- Каждой торговой сделке (buy/sell) с ценой, прогнозами profit и изменением баланса
- Каждом переобучении модели с текущими метриками и статистикой торгов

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

Подробности см. в [BEST_STRATEGY.md](BEST_STRATEGY.md) и [RESULTS.md](RESULTS.md)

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

## Лицензия

Проект для образовательных целей.
