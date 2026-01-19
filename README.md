# BTC Price Prediction Model based on LunarCrush data

Система прогнозирования цен Bitcoin с использованием LSTM нейронных сетей и оценки торговых стратегий с использованием данных LunarCrush.

## Описание

Проект реализует систему машинного обучения для предсказания цен BTC на различных временных горизонтах (1 час, 24 часа, 168 часов). Система включает:

- **Модели предсказания**: Две отдельные LSTM модели для прогнозирования цен и трендов
- **Обработка данных**: Автоматическая загрузка данных из CSV/JSON файлов в SQLite базу данных
- **Feature Engineering**: Создание технических индикаторов и временных признаков
- **Оценка стратегий**: Симуляция торговли и расчет метрик эффективности
- **Визуализация**: Построение графиков предсказаний и торговых сделок

## Основные возможности

### Прогнозирование
- Предсказание цен BTC на 1 час, 24 часа и 1 неделю вперед
- Определение направления тренда (рост/падение) с вероятностью
- Многогоризонтное предсказание в одной модели

### Оценка торговых стратегий
- Симуляция торговли с настраиваемыми параметрами
- Расчет метрик: доходность, Sharpe Ratio, максимальная просадка
- Детальное логирование всех сделок
- Визуализация результатов на графиках

### Работа с данными
- Поддержка CSV и JSON файлов (LunarCrush API v4)
- Автоматическая нормализация и очистка данных
- Хранение в SQLite базе данных
- Обновление данных из внешних источников

## Требования

- Python 3.11+
- TensorFlow 2.13+
- SQLite3
- ОС: macOS, Linux, Windows

## Установка

### 1. Клонирование репозитория

```bash
git clone <repository-url>
cd lunar-model
```

### 2. Создание виртуального окружения

```bash
python3.11 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# или
.venv\Scripts\activate  # Windows
```

### 3. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 4. Настройка окружения (опционально)

Создайте файл `.env` на основе `.env.example` для настройки подключений к внешним API (если требуется).

## Быстрый старт

### 1. Загрузка данных

Поместите CSV или JSON файлы с данными BTC в директорию `data/raw/`:

```bash
# Структура данных должна содержать колонки:
# - time (Unix timestamp)
# - close (цена закрытия)
# - high, low, open, volume (опционально)
```

Загрузите данные в базу:

```bash
python scripts/load_all_data.py
```

Проверьте количество загруженных записей:

```bash
python scripts/check_database.py
```

### 2. Обучение моделей

Есть два способа обучения моделей:

#### Вариант A: Локальное обучение (CPU)

```bash
python scripts/train_model.py
```

**Подходит для:** тестирования, небольших данных, отладки

**Преимущества:**
- Бесплатно
- Не требует дополнительных сервисов

**Недостатки:**
- Медленно (2-4 часа на CPU)
- Могут быть проблемы с зависаниями на macOS

#### Вариант B: Обучение на Modal.com (GPU) - Рекомендуется

```bash
modal run scripts/train_modal.py
```

**Подходит для:** полного обучения, больших данных, регулярного использования

**Преимущества Modal:**
- В 10-20 раз быстрее (GPU ускорение)
- Нет проблем с зависаниями на macOS
- Автоматическое сохранение и скачивание моделей

**Недостатки:**
- Требуется аккаунт Modal.com
- Платно (~$0.10-0.20 за обучение)

**Подробнее:** См. раздел [Обучение на Modal.com](#обучение-на-modalcom)

**Параметры обучения** (по умолчанию):
- `lookback`: 60 часов (окно истории)
- `forecast_horizons`: [1, 24, 168] часов
- `epochs`: 100
- `batch_size`: 32
- `patience`: 15 (early stopping)

Для пользовательских параметров:
```bash
modal run scripts/train_modal.py --epochs 50 --batch-size 64
```

### 3. Использование предсказаний

После обучения моделей (любым способом):

#### Через скрипт

```bash
python scripts/test_prediction.py
```

#### Программно

```python
from pathlib import Path
from app.predictor import load_models, predict_from_database

# Загрузка моделей
model_dir = Path("models")
price_model, trend_model = load_models(model_dir)

# Получение предсказаний
predictions = predict_from_database(
    price_model=price_model,
    trend_model=trend_model,
    lookback=60,
    forecast_horizons=[1, 24, 168]
)

print(f"Текущая цена: ${predictions['current_price']:.2f}")
for horizon, pred in predictions['predictions'].items():
    print(f"\nПрогноз на {horizon}:")
    print(f"  Цена: ${pred['price']:.2f}")
    print(f"  Изменение: {pred['price_change_pct']:+.2f}%")
    print(f"  Тренд: {pred['trend']} (вероятность: {pred['trend_probability']:.2%})")
```

### 4. Оценка торговой стратегии

```bash
python scripts/test_training.py
```

Этот скрипт обучит модели, выполнит предсказания и симулирует торговлю для каждого горизонта.

Для визуализации результатов:

```bash
python scripts/visualize_trading_log.py \
    --log models/trading_logs/trading_log_24h.csv \
    --output trading_chart.png
```

## Структура проекта

```text
lunar-model/
├── app/                    # Основной код приложения
│   ├── database.py         # Работа с SQLite БД
│   ├── data_loader.py      # Загрузка CSV/JSON файлов
│   ├── features.py         # Feature engineering
│   ├── models.py           # Определение LSTM моделей
│   ├── trainer.py          # Обучение моделей
│   ├── predictor.py        # Использование моделей для предсказаний
│   ├── evaluator.py        # Оценка моделей и торговых стратегий
│   └── utils.py            # Вспомогательные функции
├── scripts/                # Исполняемые скрипты
│   ├── train_model.py      # Обучение моделей
│   ├── train_modal.py      # Обучение моделей на Modal.com
│   ├── load_all_data.py    # Загрузка данных в БД
│   ├── test_prediction.py  # Тестирование предсказаний
│   ├── test_training.py    # Полный цикл обучения и оценки
│   ├── evaluate_models.py  # Оценка обученных моделей
│   └── visualize_trading_log.py  # Визуализация торговых сделок
├── data/                   # Данные (не в репозитории)
│   ├── raw/                # Исходные CSV/JSON файлы
│   └── database/           # SQLite база данных
├── models/                 # Сохраненные модели (не в репозитории)
├── plots/                  # Графики (не в репозитории)
├── trading_logs/           # Логи торговых сделок (не в репозитории)
├── lunarcrush/             # Документация по стратегиям прогнозирования
│   └── forecast_strategy.md # Подробное руководство по методам прогнозирования
├── requirements.txt        # Зависимости Python
└── README.md              # Документация
```

## Архитектура моделей

### Модель предсказания цен (Regression)
- **Архитектура**: Multi-output LSTM
- **Вход**: Последовательность из 60 временных шагов × 57 признаков
- **Выход**: 3 значения цены (1h, 24h, 168h)
- **Функция потерь**: MSE (Mean Squared Error)
- **Метрики**: MAE (Mean Absolute Error)

### Модель предсказания тренда (Classification)
- **Архитектура**: Multi-output LSTM с сигмоидной активацией
- **Вход**: Та же последовательность, что и для модели цен
- **Выход**: 3 вероятности тренда (1h, 24h, 168h)
- **Функция потерь**: Binary Crossentropy
- **Метрики**: Accuracy

### Особенности архитектуры
- Два LSTM слоя с dropout для регуляризации
- Полносвязные слои перед выходом
- Early stopping для предотвращения переобучения
- ReduceLROnPlateau для адаптивной скорости обучения

## Признаки (Features)

Система создает следующие группы признаков:

### Технические индикаторы
- **Moving Averages**: SMA 7, 14, 30 дней
- **Exponential Moving Averages**: EMA 7, 14, 30 дней
- **RSI**: Relative Strength Index (14 периодов)
- **MACD**: MACD, Signal, Histogram
- **Bollinger Bands**: Upper, Middle, Lower
- **ATR**: Average True Range (14 периодов)

### Временные признаки
- Hour, Day of Week, Day of Month, Month
- Циклическое кодирование (sin/cos) для часа и дня недели

### Ценовые признаки
- Price change (процентное и абсолютное)
- Lag features (1, 2, 3, 5, 7 шагов назад)
- Rolling statistics (mean, std, min, max за 7 периодов)

### Объемные признаки
- Volume SMA (если доступно)

## Обучение на Modal.com

### Установка Modal

#### 1. Установите Modal CLI

```bash
pip install modal
```

#### 2. Аутентификация в Modal

```bash
modal token new
```

Следуйте инструкциям для создания токена доступа.

### Использование

#### Базовое использование (с параметрами по умолчанию)

```bash
modal run scripts/train_modal.py
```

Параметры по умолчанию:
- Epochs: 100
- Batch size: 32
- Patience: 15
- Lookback: 60

#### С пользовательскими параметрами

```bash
modal run scripts/train_modal.py \
    --epochs 50 \
    --batch-size 64 \
    --patience 10 \
    --lookback 60 \
    --data-limit 10000
```

### Параметры командной строки

- `--epochs`: Количество эпох обучения (по умолчанию: 100)
- `--batch-size`: Размер батча (по умолчанию: 32)
- `--patience`: Терпение для early stopping (по умолчанию: 15)
- `--lookback`: Размер окна истории в часах (по умолчанию: 60)
- `--data-limit`: Ограничение количества записей из БД (по умолчанию: все данные)

### Процесс работы

1. **Загрузка данных**: Скрипт загружает данные из локальной SQLite базы данных
2. **Сериализация**: Данные сериализуются и отправляются в Modal
3. **Обучение на GPU**: Модели обучаются на NVIDIA T4 GPU в облаке
4. **Сохранение**: Модели сохраняются в Modal Volume (персистентное хранилище)
5. **Скачивание**: Обученные модели автоматически скачиваются в локальную директорию `models/`

### Структура файлов

После выполнения скрипта в директории `models/` будут сохранены:

- `price_model_best.h5` - лучшая модель предсказания цен
- `trend_model_best.h5` - лучшая модель предсказания трендов
- `price_model_final.h5` - финальная модель цен (если best недоступна)
- `trend_model_final.h5` - финальная модель трендов (если best недоступна)
- `model_metadata.json` - метаданные о процессе обучения

### Оценка времени выполнения

На GPU (T4) обучение обычно занимает:
- **Подготовка данных**: ~10-30 секунд
- **Обучение price модели**: ~5-15 минут (100 эпох)
- **Обучение trend модели**: ~5-15 минут (100 эпох)
- **Скачивание моделей**: ~10-30 секунд

**Итого**: примерно 10-30 минут для полного цикла обучения

Это значительно быстрее, чем на CPU локально (где может занять часы).

### Стоимость

Modal.com использует pay-as-you-go модель:
- T4 GPU: ~$0.40/час
- Примерная стоимость одного обучения: $0.07 - $0.20

Использование CPU (если GPU не требуется): ~$0.10/час

### Сравнение с локальным обучением

| Параметр | Локально (CPU) | Modal (GPU) |
|----------|----------------|-------------|
| Время обучения (100 эпох) | 2-4 часа | 10-30 минут |
| Зависания на macOS | Возможны | Нет |
| Стоимость | Бесплатно | ~$0.10-0.20 |
| Требуется GPU локально | Нет | Нет |

### Примеры использования

#### Быстрое тестирование (меньше эпох)

```bash
modal run scripts/train_modal.py --epochs 10 --batch-size 64
```

#### Полное обучение на всех данных

```bash
modal run scripts/train_modal.py --epochs 100 --batch-size 32
```

#### Обучение на подмножестве данных (для тестирования)

```bash
modal run scripts/train_modal.py --epochs 50 --data-limit 5000
```

### Устранение неполадок

#### Ошибка: "ModuleNotFoundError"

Убедитесь, что директория `app/` существует и содержит все необходимые модули:
- `app/features.py`
- `app/trainer.py`
- `app/models.py`

#### Ошибка: "No data in database"

Загрузите данные перед запуском обучения:

```bash
python scripts/load_all_data.py
```

#### Ошибка аутентификации Modal

Выполните повторную аутентификацию:

```bash
modal token new
```

#### Модели не скачиваются

Проверьте, что Modal Volume создан корректно. Скрипт автоматически создаст volume при первом запуске.

## Метаданные моделей

Система автоматически сохраняет метаданные о процессе обучения моделей в файл `model_metadata.json` в директории с моделями.

### Формат метаданных

Файл `models/model_metadata.json` содержит:

```json
{
  "created_at": "2025-12-15T20:00:00",
  "training_platform": "modal",
  "training_config": {
    "epochs": 100,
    "batch_size": 32,
    "patience": 15,
    "lookback": 60,
    "forecast_horizons": [1, 24, 168],
    "test_size": 0.15,
    "val_size": 0.15,
    "target_col": "close"
  },
  "data_info": {
    "record_count": 5000,
    "last_timestamp": 1702656000,
    "last_record_index": 4999,
    "first_timestamp": 1700000000,
    "first_record_index": 0,
    "sequences_count": 4762,
    "train_samples": 2800,
    "val_samples": 600,
    "test_samples": 600
  }
}
```

### Важные поля

- `last_record_index` - индекс последней записи в базе данных, которая использовалась для обучения
- `last_timestamp` - временная метка последней записи обучения
- `training_config.lookback` - размер окна истории, используется для предсказаний

### Как это используется

#### test_prediction.py

Автоматически читает метаданные и:
1. Использует только данные **после** `last_record_index` для предсказаний
2. Берет последние `lookback` записей из данных после обучения
3. Гарантирует отсутствие перекрытия с обучающими данными

#### evaluate_models.py

Автоматически читает метаданные и:
1. Использует данные только **до** `last_record_index` для оценки
2. Правильно разделяет данные на train/val/test так же, как при обучении
3. Использует правильные параметры `lookback` и `forecast_horizons` из метаданных

### Автоматическое сохранение

Метаданные автоматически сохраняются при обучении:
- `train_model.py` → `training_platform: "local"`
- `train_modal.py` → `training_platform: "modal"`

### Проверка метаданных

Проверить наличие метаданных:

```bash
cat models/model_metadata.json
```

### Обратная совместимость

Если метаданные отсутствуют:
- Скрипты используют значения по умолчанию
- Предупреждают о возможном перекрытии данных
- Работают как раньше (для старых моделей)

## Понимание перекрытия данных между обучением и предсказанием

### Как работает загрузка данных

#### При обучении на Modal с `--data-limit 5000`

```python
# В train_modal.py
df = get_data(limit=5000)  # ORDER BY time ASC LIMIT 5000
```

Это берет **первые 5000 записей** (старейшие данные) из базы.

#### При предсказании в `test_prediction.py`

```python
# В test_prediction.py -> predict_from_database
df = get_data(limit=None)  # ORDER BY time ASC (все данные)

# Затем в prepare_prediction_input
sequence = df_scaled.iloc[-lookback:].values  # Последние 60 записей
```

Это берет **последние 60 записей** из всех доступных данных.

### Сценарии

#### Сценарий 1: В базе больше данных, чем использовалось для обучения ✅

**Пример:** В базе 10000 записей, обучение на 5000

- **Обучение:** записи 0-4999 (первые 5000)
- **Предсказание:** записи 9940-9999 (последние 60)

**Результат:** ✅ НЕТ перекрытия - предсказание использует новые данные

#### Сценарий 2: В базе столько же или меньше данных ⚠️

**Пример:** В базе 5000 записей, обучение на 5000

- **Обучение:** записи 0-4999 (все 5000)
- **Предсказание:** записи 4940-4999 (последние 60)

**Результат:** ⚠️ ЕСТЬ перекрытие - предсказание использует данные из обучающего набора!

### Важно понимать

`test_prediction.py` **НЕ знает**, какие данные использовались для обучения. Он просто:
1. Берет все данные из базы
2. Использует последние 60 записей для предсказания
3. Предсказывает будущее на основе этих последних данных

### Решение проблемы перекрытия

#### Вариант 1: Использовать больше данных для обучения

Если в базе 10000 записей, обучите на 8000:

```bash
modal run scripts/train_modal.py --data-limit 8000 --epochs 50 --batch-size 64
```

Тогда:
- Обучение: записи 0-7999
- Предсказание: записи 9940-9999
- ✅ Нет перекрытия

#### Вариант 2: Убедиться, что база содержит новые данные

После обучения добавьте новые данные в базу:

```bash
# После обучения на 5000 записей, добавьте еще данные
python scripts/load_all_data.py  # Загрузить новые данные

# Теперь в базе больше записей, предсказание использует новые
python scripts/test_prediction.py
```

#### Вариант 3: Использовать evaluate_models.py

`evaluate_models.py` правильно разделяет данные на train/val/test и использует только тестовый набор:

```bash
# Обучить на Modal
modal run scripts/train_modal.py --data-limit 5000 --epochs 50 --batch-size 64

# Оценить (правильно разделит данные)
python scripts/evaluate_models.py
```

### Рекомендация

Для `test_prediction.py` (предсказание на будущее):
- Убедитесь, что в базе есть данные **новее** тех, что использовались для обучения
- Или используйте меньше данных для обучения, оставив "запас" для предсказаний

Для `evaluate_models.py` (оценка на тестовом наборе):
- Автоматически правильно разделяет данные
- Не требует дополнительных проверок

## Торговая стратегия

### Обзор

Система оценки торговой стратегии для BTC с использованием предсказаний моделей LSTM. Реализована упрощенная симуляция торговли с фиксированной суммой покупки.

### Основные параметры

- **Начальный депозит**: $1000 USD
- **Фиксированная сумма покупки**: $100 USD за сделку
- **Разрешены отрицательные балансы**: Да (можно уходить в долг)
- **Комиссия**: 0.1% за транзакцию
- **Минимальное изменение цены**: 1.0% для генерации сигнала
- **Минимальная уверенность**: 60% для совершения сделки

### Использование торговой стратегии

#### 1. Оценка торговой стратегии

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

#### 2. Генерация торговых сигналов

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

#### 3. Симуляция торговли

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

### Формат торгового лога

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

### Визуализация торговых результатов

#### Командная строка

```bash
python scripts/visualize_trading_log.py \
    --log models/trading_logs/trading_log_24h.csv \
    --output trading_chart.png \
    --title "Trading Strategy 24h"
```

#### Программный способ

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

### Метрики оценки

#### Финансовые метрики

- **Total Return** - Общая доходность стратегии (%)
- **Sharpe Ratio** - Риск-скорректированная доходность
- **Profit Factor** - Отношение прибылей к убыткам
- **Maximum Drawdown** - Максимальная просадка (%)

#### Торговые метрики

- **Win Rate** - Процент прибыльных сделок
- **Average Profit** - Средняя прибыль на сделку
- **Total Trades** - Общее количество сделок

#### Метрики точности времени

- **Buy Timing Accuracy** - Точность времени покупки (%)
- **Sell Timing Accuracy** - Точность времени продажи (%)
- **Average Timing Accuracy** - Средняя точность времени (%)

### Хорошие показатели

- ✅ Total Return > 0% - Стратегия прибыльна
- ✅ Win Rate > 50% - Больше прибыльных сделок
- ✅ Sharpe Ratio > 1.0 - Хорошая доходность с учетом риска
- ✅ Profit Factor > 1.5 - Прибыли значительно превышают убытки
- ✅ Timing Accuracy > 60% - Хорошее предсказание времени входа/выхода
- ✅ Max Drawdown < -20% - Приемлемый уровень риска

### Важные замечания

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

## Рабочий процесс

### Типичный сценарий использования

```bash
# 1. Загрузить новые данные
python scripts/load_all_data.py

# 2. Обучить модели на Modal (рекомендуется)
modal run scripts/train_modal.py --epochs 100 --batch-size 32

# 3. Получить предсказания
python scripts/test_prediction.py
```

### Еженедельное обновление

```bash
# 1. Обновить данные
python scripts/update_data.py  # Если есть скрипт обновления
# или
python scripts/load_all_data.py  # Загрузить все данные заново

# 2. Переобучить модели
modal run scripts/train_modal.py

# 3. Проверить предсказания
python scripts/test_prediction.py
```

### Полный цикл с оценкой стратегии

Для полной оценки модели и торговой стратегии:

```bash
# 1. Загрузить данные
python scripts/load_all_data.py

# 2. Обучить модели
modal run scripts/train_modal.py

# 3. Полный тест с оценкой торговой стратегии
python scripts/test_training.py
```

Этот скрипт включает:
- Обучение моделей (если не обучены)
- Оценку на тестовом наборе
- Симуляцию торговли
- Расчет метрик эффективности

### Быстрый старт: Обучение на Modal и оценка

#### Пошаговая инструкция

##### Шаг 1: Проверка данных

Убедитесь, что в базе есть данные:

```bash
python scripts/check_database.py
```

Если данных нет, загрузите их:

```bash
python scripts/load_all_data.py
```

##### Шаг 2: Обучение на Modal с ограничением данных

Обучите модели на Modal, ограничив количество данных для быстрого тестирования:

```bash
# Пример: обучить на 5000 записей
modal run scripts/train_modal.py --data-limit 5000 --epochs 50 --batch-size 64

# Или на 10000 записей с полными параметрами
modal run scripts/train_modal.py --data-limit 10000 --epochs 100 --batch-size 32
```

**Параметры:**
- `--data-limit 5000` - использовать только последние 5000 записей из базы
- `--epochs 50` - количество эпох (меньше для быстрого теста)
- `--batch-size 64` - размер батча (больше = быстрее обучение)

После выполнения модели будут автоматически скачаны в `models/`.

##### Шаг 3: Проверка моделей

Убедитесь, что модели загружены:

```bash
ls -lh models/*.h5
```

Должны быть файлы:
- `price_model_best.h5` или `price_model_final.h5`
- `trend_model_best.h5` или `trend_model_final.h5`

##### Шаг 4: Оценка моделей с торговой стратегией

Используйте скрипт оценки, который использует уже обученные модели:

```bash
python scripts/evaluate_models.py
```

Этот скрипт:
- Автоматически читает метаданные из `models/model_metadata.json`
- Использует данные только **до** границы обучения (правильное разделение)
- Загрузит обученные модели из `models/`
- Оценит их на тестовом наборе данных
- Проведет симуляцию торговой стратегии
- Сохранит результаты в `models/trading_logs/`

**Важно:** Скрипт автоматически использует правильное разделение данных благодаря метаданным.

##### Шаг 5 (опционально): Простое тестирование предсказаний

Для быстрой проверки предсказаний:

```bash
python scripts/test_prediction.py
```

**Автоматическое разделение данных:**
- Скрипт автоматически читает метаданные из `models/model_metadata.json`
- Использует только данные **после** границы обучения (после `last_record_index`)
- Берет последние `lookback` записей из данных после обучения
- Гарантирует отсутствие перекрытия с обучающими данными

**Если метаданных нет:**
- Скрипт использует все данные из базы (обратная совместимость)
- Предупреждает о возможном перекрытии

### Примеры команд

#### Быстрое тестирование (5000 записей, 20 эпох)

```bash
# 1. Обучить
modal run scripts/train_modal.py --data-limit 5000 --epochs 20 --batch-size 64

# 2. Оценить
python scripts/evaluate_models.py

# 3. Протестировать предсказания (опционально)
python scripts/test_prediction.py
```

#### Среднее обучение (10000 записей, 50 эпох)

```bash
# 1. Обучить
modal run scripts/train_modal.py --data-limit 10000 --epochs 50 --batch-size 32

# 2. Оценить
python scripts/evaluate_models.py
```

#### Полное обучение (все данные, 100 эпох)

```bash
# 1. Обучить (без --data-limit используется все)
modal run scripts/train_modal.py --epochs 100 --batch-size 32

# 2. Оценить
python scripts/evaluate_models.py
```

### Важные замечания по ограничению данных

#### Ограничение данных

Когда вы используете `--data-limit 5000`, Modal берет **первые** 5000 записей из базы данных (старейшие):
- Данные отсортированы по времени (ASC, от старых к новым)
- Используются первые 5000 записей для обучения
- Граница обучения сохраняется в метаданных
- Скрипты оценки автоматически используют правильное разделение данных

#### Использование test_training.py

⚠️ **Важно:** `scripts/test_training.py` **переобучает** модели локально. Если вы хотите использовать уже обученные модели на Modal, используйте `scripts/evaluate_models.py` вместо него.

Если все же нужно использовать `test_training.py`:
```bash
python scripts/test_training.py
```
Он обучит модели заново с упрощенными параметрами (3 эпохи, меньше данных).

### Рекомендуемый рабочий процесс

```bash
# 1. Загрузить данные (если нужно)
python scripts/load_all_data.py

# 2. Обучить на Modal с ограничением данных (быстро)
modal run scripts/train_modal.py --data-limit 5000 --epochs 50 --batch-size 64

# 3. Оценить обученные модели
python scripts/evaluate_models.py

# 4. Протестировать предсказания (опционально)
python scripts/test_prediction.py
```

### Сравнение скриптов

| Скрипт | Обучение | Оценка | Торговая стратегия |
|--------|----------|--------|-------------------|
| `train_modal.py` | ✅ (на Modal) | ❌ | ❌ |
| `evaluate_models.py` | ❌ | ✅ | ✅ |
| `test_training.py` | ✅ (локально) | ✅ | ✅ |
| `test_prediction.py` | ❌ | ❌ | ❌ (только предсказания) |

## Использование API

### Загрузка данных

```python
from app.data_loader import load_all_data_to_db
from pathlib import Path

data_dir = Path("data/raw")
load_all_data_to_db(data_dir)
```

### Обучение моделей

```python
from app.database import get_data
from app.trainer import train_models
from pathlib import Path

# Загрузка данных
df = get_data()

# Обучение
price_model, trend_model, training_info = train_models(
    df=df,
    target_col='close',
    lookback=60,
    forecast_horizons=[1, 24, 168],
    epochs=100,
    batch_size=32,
    patience=15,
    model_dir=Path("models")
)
```

### Предсказания

```python
from app.predictor import load_models, predict_from_database
from pathlib import Path

# Загрузка моделей
model_dir = Path("models")
price_model, trend_model = load_models(model_dir)

# Предсказание
predictions = predict_from_database(
    price_model=price_model,
    trend_model=trend_model,
    lookback=60,
    forecast_horizons=[1, 24, 168]
)
```

### Оценка торговой стратегии

```python
from app.evaluator import evaluate_trading_strategy, print_trading_metrics

trading_results = evaluate_trading_strategy(
    current_prices=current_prices,
    y_true_prices=future_prices,
    y_pred_prices=predicted_prices,
    y_true_trends=actual_trends,
    y_pred_trends=predicted_trends,
    forecast_horizon=24,
    min_price_change_pct=1.0,
    min_confidence=0.6,
    initial_capital=1000.0,
    fixed_trade_amount=100.0,
    save_log_path="trading_log.csv"
)

print_trading_metrics(trading_results)
```

## Метрики оценки моделей

### Метрики предсказания цен
- **MAE** (Mean Absolute Error): Средняя абсолютная ошибка
- **RMSE** (Root Mean Squared Error): Корень из средней квадратичной ошибки
- **MAPE** (Mean Absolute Percentage Error): Средняя абсолютная процентная ошибка
- **R²**: Коэффициент детерминации

### Метрики предсказания тренда
- **Accuracy**: Точность классификации
- **Precision**: Точность для класса "рост"
- **Recall**: Полнота для класса "рост"
- **F1-Score**: Гармоническое среднее precision и recall

### Метрики торговой стратегии
- **Total Return**: Общая доходность (%)
- **Sharpe Ratio**: Риск-скорректированная доходность
- **Profit Factor**: Отношение прибылей к убыткам
- **Maximum Drawdown**: Максимальная просадка (%)
- **Win Rate**: Процент прибыльных сделок
- **Average Profit**: Средняя прибыль на сделку

## Примеры использования системы

### Пример 1: Полный цикл обучения и оценки

```bash
# 1. Загрузить данные
python scripts/load_all_data.py

# 2. Обучить модели
python scripts/train_model.py

# 3. Протестировать предсказания
python scripts/test_prediction.py

# 4. Оценить торговую стратегию
python scripts/test_training.py
```

### Пример 2: Быстрое тестирование с малым набором данных

```bash
python scripts/minimal_training_test.py
```

### Пример 3: Визуализация торговых сделок

```bash
python scripts/visualize_trading_log.py \
    --log models/trading_logs/trading_log_24h.csv \
    --output results/trading_24h.png \
    --title "Trading Strategy 24h Horizon"
```

## Проверка наличия моделей

Скрипт `test_prediction.py` автоматически проверяет наличие моделей и подскажет, если их нужно обучить:

```bash
python scripts/test_prediction.py
```

Если модели отсутствуют, вы увидите:

```text
❌ Model files not found in models/
💡 Please train models first using one of:
   - Local training: python scripts/train_model.py
   - Cloud training (GPU): modal run scripts/train_modal.py
```

## Где находятся модели?

После обучения (локального или на Modal) модели сохраняются в:

```text
models/
├── price_model_best.h5      # Лучшая модель цен (early stopping)
├── trend_model_best.h5      # Лучшая модель трендов (early stopping)
├── price_model_final.h5     # Финальная модель цен (fallback)
└── trend_model_final.h5     # Финальная модель трендов (fallback)
```

Скрипт `test_prediction.py` автоматически использует:
1. Сначала ищет `*_best.h5` (лучшие модели)
2. Если не найдены, использует `*_final.h5` (финальные модели)

## Рекомендации

### Когда использовать локальное обучение

- Тестирование параметров с малым количеством эпох
- Небольшие наборы данных
- Отладка кода
- Нет доступа к Modal.com

### Когда использовать Modal.com

- Полное обучение с 100+ эпохами
- Большие наборы данных (10k+ записей)
- Регулярное переобучение
- Нужна скорость

### Оптимальная конфигурация для Modal

```bash
# Быстрое тестирование
modal run scripts/train_modal.py --epochs 10 --batch-size 64

# Полное обучение
modal run scripts/train_modal.py --epochs 100 --batch-size 32

# С ограничением данных (для теста)
modal run scripts/train_modal.py --epochs 50 --data-limit 5000
```

## Известные ограничения

1. **macOS и TensorFlow**: На macOS могут возникать проблемы с MPS (Metal Performance Shaders). Система настроена на использование CPU по умолчанию для избежания зависаний.

2. **Память**: Для больших наборов данных (>100k записей) может потребоваться увеличение объема памяти или обработка батчами.

3. **Данные**: Требуется минимально 1000 записей для приемлемого качества моделей. Рекомендуется 10k+ записей для лучших результатов.

4. **Время обучения**: Обучение на CPU может занять значительное время (несколько часов для больших наборов данных).

## Устранение неполадок и решение проблем

### Проблема: Модели не обучаются / зависают

**Решение**: Убедитесь, что используется CPU (установлено `CUDA_VISIBLE_DEVICES=-1`). Для macOS это критично.

### Проблема: Недостаточно данных

**Решение**: Загрузите больше данных через `scripts/load_all_data.py` или используйте `scripts/load_data.py` для добавления новых файлов.

### Проблема: Ошибки при загрузке моделей

**Решение**: Убедитесь, что модели обучены и находятся в директории `models/`. Проверьте наличие файлов `price_model_best.h5` и `trend_model_best.h5`.

### Проблема: Низкая точность предсказаний

**Решения**:
- Увеличьте количество данных для обучения
- Увеличьте количество эпох
- Настройте архитектуру модели (количество LSTM единиц, dropout)
- Проверьте качество входных данных

### Проблема: Модели не найдены после обучения на Modal

**Решение:**
1. Убедитесь, что обучение завершилось успешно
2. Проверьте логи Modal - должны быть сообщения о скачивании
3. Проверьте директорию `models/` вручную

### Проблема: test_prediction.py не может загрузить модели

**Решение:**
1. Проверьте, что файлы `*.h5` существуют в `models/`
2. Убедитесь, что файлы не повреждены (размер > 0)
3. Попробуйте переобучить модели

### Проблема: Предсказания выглядят некорректно

**Решение:**
1. Убедитесь, что данные актуальны
2. Проверьте, что в базе достаточно данных (минимум 60 записей)
3. Переобучите модели на свежих данных

### Проблема: evaluate_models.py выдает ошибку

**Решение:**
1. Убедитесь, что модели обучены с метаданными (новые модели)
2. Проверьте наличие файла `models/model_metadata.json`
3. Проверьте, что в базе достаточно данных (минимум 1000 записей)
4. Убедитесь, что модели не повреждены

### Проблема: Метаданные отсутствуют

**Решение:**
Переобучите модели - они автоматически создадут метаданные:
```bash
modal run scripts/train_modal.py --data-limit 5000 --epochs 50 --batch-size 64
```

## Дополнительные скрипты

- `scripts/check_database.py` - Проверка количества записей в БД
- `scripts/update_data.py` - Обновление данных из внешних источников
- `scripts/test_data_quality.py` - Проверка качества данных перед обучением
- `scripts/test_trading_strategy.py` - Быстрое тестирование торговой стратегии
- `scripts/train_modal.py` - Обучение моделей на Modal.com (GPU)
- `scripts/evaluate_models.py` - Оценка обученных моделей с правильным разделением данных
- `scripts/visualize_trading_log.py` - Визуализация результатов торговли

## Дополнительная документация

- [LUNARCRUSH_STRATEGY.md](LUNARCRUSH_STRATEGY.md) - Подробное руководство по методам прогнозирования криптовалют, включая анализ социальных источников, on-chain данных и технических индикаторов
- [DATA_OVERLAP_EXPLANATION.md](DATA_OVERLAP_EXPLANATION.md) - Понимание перекрытия данных между обучением и предсказанием
- [TRADING_README.md](TRADING_README.md) - Система оценки торговой стратегии для BTC с использованием предсказаний моделей LSTM. Реализована упрощенная симуляция торговли с фиксированной суммой покупки.
- [MODAL_README.md](MODAL_README.md)

## Автор и лицензия

Сабадаш Вячеслав

Лицензия: MIT
