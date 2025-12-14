# Руководство по обновлению данных LunarCrush

## Обзор

Приложение использует LunarCrush API v4 для получения данных о BTC. Данные хранятся в SQLite базе данных и могут быть обновлены инкрементально.

## Доступ к данным LunarCrush

### API ключ (обязательно)

LunarCrush API v4 **требует API ключ** для доступа к данным:
- ✅ Полный доступ к временным рядам
- ✅ Исторические данные
- ✅ Социальные метрики и сентимент

**Без API ключа работа невозможна.**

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

### 1. Начальная загрузка данных

Для первой загрузки данных из JSON файла:

```bash
python scripts/load_initial_data.py
```

Или указать конкретный файл:

```bash
python scripts/load_initial_data.py --json-file data/raw/lunar_coins_series.json
```

Скрипт автоматически:
- Очистит существующую базу данных
- Загрузит данные из JSON файла
- Валидирует и сохранит данные

### 2. Проверка состояния базы данных

Проверьте текущее состояние базы данных:

```bash
python scripts/check_database.py
```

Скрипт покажет:
- Общее количество записей
- Первую и последнюю запись
- Временной диапазон данных

### 3. Обновление данных через API

Обновите данные с последней записи до сегодня:

```bash
# С использованием переменной окружения
export LUNARCRUSH_API_KEY=your_key
python scripts/update_data.py

# Или передать ключ напрямую
python scripts/update_data.py --api-key your_key

# Или указать начальное время вручную
python scripts/update_data.py --start-time 1609448400
```

**Важно**: Скрипт автоматически определяет последний timestamp в базе данных и загружает только новые данные.

### 3. Автоматическое обновление

Настройте автоматическое обновление через cron (Linux/Mac):

```bash
# Редактировать crontab
crontab -e

# Добавить задачу на обновление каждый час
0 * * * * cd /path/to/lunar-model && /path/to/venv/bin/python scripts/update_data.py
```

Или используйте скрипт `scripts/continuous_retraining.py`, который уже включает проверку новых данных.

## Структура данных (API v4)

Скрипт обновления получает следующие данные из LunarCrush API v4:

**Ценовые данные:**
- `time` - Unix timestamp
- `close`, `open`, `high`, `low` - цены
- `volume_24h` - объем за 24 часа
- `market_cap` - рыночная капитализация
- `circulating_supply` - циркулирующее предложение

**Социальные метрики:**
- `sentiment` - общий сентимент
- `spam` - количество спама
- `social_dominance` - социальное доминирование
- `contributors_active` - активные контрибьюторы
- `contributors_created` - новые контрибьюторы
- `interactions` - взаимодействия
- `posts_active` - активные посты
- `posts_created` - созданные посты

**Дополнительные метрики:**
- `galaxy_score` - Galaxy Score
- `alt_rank` - Alt Rank
- `market_dominance` - доминирование на рынке

**API Endpoint:**
```
GET https://lunarcrush.com/api4/public/coins/1/time-series/v2
Parameters: bucket=hour&interval=all&start={start}&end={end}
Headers: Authorization: Bearer {API_KEY}
```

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

## Формат данных

Данные загружаются в формате JSON с следующей структурой:

```json
{
  "config": {
    "bucket": "hour",
    "interval": "all",
    "start": 1609448400,
    "end": 1765227600,
    "symbol": "BTC"
  },
  "data": [
    {
      "time": 1609448400,
      "close": 29078.61,
      "open": 29078.61,
      "high": 29078.61,
      "low": 29078.61,
      "volume_24h": 46894460839,
      "market_cap": 540478159059,
      "sentiment": 78,
      "social_dominance": 42.3661,
      ...
    }
  ]
}
```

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

- [LunarCrush API Documentation](https://lunarcrush.com/developers/api)
- Проект использует SQLite для хранения данных в `data/database/btc_data.db`
- Данные обновляются инкрементально на основе последнего timestamp в базе
