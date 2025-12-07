# Руководство по обновлению данных LunarCrush

## Текущая ситуация

Ваша база данных содержит данные до timestamp **1763157600** (примерно 15 ноября 2025 года).

## Доступ к данным LunarCrush

### Без API ключа (ограниченный доступ)

LunarCrush API v2 предоставляет **ограниченный** доступ без ключа:
- ✅ Базовые endpoints работают
- ❌ Исторические данные ограничены
- ❌ Полный доступ к временным рядам требует ключа

### С API ключом (рекомендуется)

Для обновления данных с последней записи до сегодняшнего дня **необходим API ключ**.

## Получение API ключа

1. Зарегистрируйтесь на [LunarCrush](https://lunarcrush.com/)
2. Перейдите в раздел API/Developer
3. Создайте API ключ
4. Сохраните ключ в переменную окружения:
   ```bash
   export LUNARCRUSH_API_KEY=your_api_key_here
   ```
   
   Или добавьте в `.env` файл (не коммитьте его в git):
   ```
   LUNARCRUSH_API_KEY=your_api_key_here
   ```

## Использование скриптов

### 1. Проверка состояния базы данных

Проверьте текущее состояние базы данных:

```bash
python scripts/check_database.py
```

Скрипт покажет:
- Общее количество записей
- Первую и последнюю запись
- Сколько данных отсутствует
- Пропуски в данных за 2025 год

### 2. Обновление данных

Обновите данные с последней записи до сегодня:

```bash
# С использованием переменной окружения
export LUNARCRUSH_API_KEY=your_key
python scripts/update_data.py

# Или передать ключ напрямую
python scripts/update_data.py --api-key your_key

# Или указать начальное время вручную
python scripts/update_data.py --start-time 1763157600
```

### 3. Автоматическое обновление

Настройте автоматическое обновление через cron (Linux/Mac):

```bash
# Редактировать crontab
crontab -e

# Добавить задачу на обновление каждый час
0 * * * * cd /path/to/lunar-model && /path/to/venv/bin/python scripts/update_data.py
```

Или используйте скрипт `scripts/continuous_retraining.py`, который уже включает проверку новых данных.

## Структура данных

Скрипт обновления получает следующие данные из LunarCrush API:

**Ценовые данные:**
- `time` - Unix timestamp
- `close`, `open`, `high`, `low` - цены
- `volume`, `volume_24h` - объемы
- `market_cap` - рыночная капитализация

**Социальные метрики:**
- `tweets`, `tweet_retweets`, `tweet_replies`, `tweet_favorites`
- `reddit_posts`, `reddit_comments`
- `social_score`, `social_volume`
- `average_sentiment`, `sentiment`

**Дополнительные метрики:**
- `galaxy_score`, `price_score`
- `volatility`, `alt_rank`
- `contributors_active`, `interactions`
- И другие...

## Обработка ошибок

### Ошибка "No API key provided"

Установите переменную окружения:
```bash
export LUNARCRUSH_API_KEY=your_key
```

### Ошибка "API request failed"

Возможные причины:
1. Неверный API ключ
2. Превышен лимит запросов
3. Проблемы с сетью

Проверьте:
- Правильность API ключа
- Лимиты вашего тарифа LunarCrush
- Интернет-соединение

### Ошибка "No data received"

API может не вернуть данные если:
- Указанный временной диапазон слишком большой
- Нет данных за указанный период
- API ключ не имеет доступа к историческим данным

Попробуйте:
- Разбить запрос на меньшие периоды
- Проверить доступность данных на сайте LunarCrush
- Использовать другой метод получения данных

## Альтернативные источники данных

Если API ключ недоступен, можно использовать:

### Binance API (бесплатно)
- Ценовые данные (OHLCV)
- Не включает социальные метрики

### CryptoDataDownload
- Исторические данные в CSV
- Бесплатный доступ
- Не включает социальные метрики

### CoinGecko API
- Базовые метрики
- Бесплатный tier доступен
- Ограниченные социальные метрики

**Важно:** Эти источники не предоставляют полный набор социальных метрик LunarCrush, которые используются в модели.

## Рекомендации

1. **Получите API ключ** для полного доступа к данным
2. **Настройте автоматическое обновление** через cron или scheduler
3. **Мониторьте пропуски данных** регулярно запуская `check_database.py`
4. **Сохраняйте резервные копии** базы данных перед обновлениями
5. **Проверяйте качество данных** после обновления

## Примеры использования

### Проверка и обновление за один раз

```bash
# Проверить состояние
python scripts/check_database.py

# Обновить данные
python scripts/update_data.py

# Проверить снова
python scripts/check_database.py
```

### Обновление конкретного периода

```bash
# Обновить данные с 1 января 2025
python scripts/update_data.py --start-time $(date -d "2025-01-01" +%s)
```

### Использование в Python скрипте

```python
import os
from scripts.update_data import update_data_from_lunarcrush

api_key = os.getenv("LUNARCRUSH_API_KEY")
update_data_from_lunarcrush(api_key=api_key)
```

## Дополнительная информация

- [LunarCrush API Documentation](https://lunarcrush.com/developers/docs)
- [LunarCrush Python Package](https://pypi.org/project/lunarcrush/)
- Проект использует SQLite для хранения данных в `data/database/btc_data.db`
