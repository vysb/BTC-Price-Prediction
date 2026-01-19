"""Estimate training time for BTC prediction models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.database import get_data_count
from app.models import create_price_prediction_model
from tensorflow import keras
import tensorflow as tf


def main():
    """Estimate training time."""
    print("=" * 80)
    print("ОЦЕНКА ВРЕМЕНИ ОБУЧЕНИЯ МОДЕЛИ")
    print("=" * 80)
    
    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    has_gpu = len(gpus) > 0
    
    print(f"\n🖥️  Окружение:")
    print(f"  CPU: доступен")
    print(f"  GPU: {'✅ доступен' if has_gpu else '❌ недоступен'}")
    if has_gpu:
        for i, gpu in enumerate(gpus):
            print(f"    GPU {i}: {gpu.name}")
    
    # Get data info
    data_count = get_data_count()
    lookback = 60
    n_features = 57
    forecast_horizons = [1, 24, 168]
    
    print(f"\n📊 Данные:")
    print(f"  Записей в БД: {data_count:,}")
    print(f"  Последовательностей (lookback={lookback}): ~{data_count - lookback:,}")
    print(f"  Размер последовательности: {lookback} x {n_features}")
    
    # Model architecture
    print(f"\n🏗️  Архитектура модели (полная):")
    print(f"  LSTM units: [128, 64]")
    print(f"  Вход: ({lookback}, {n_features})")
    print(f"  Выходы: {len(forecast_horizons)} (multi-output)")
    
    input_shape = (lookback, n_features)
    model = create_price_prediction_model(
        input_shape=input_shape,
        forecast_horizons=forecast_horizons,
        lstm_units=[128, 64]
    )
    
    total_params = model.count_params()
    print(f"  Параметров модели: {total_params:,}")
    
    # Training configuration
    batch_size = 32
    epochs = 100
    batches_per_epoch = (data_count - lookback) // batch_size
    
    print(f"\n⚙️  Конфигурация обучения:")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Batches per epoch: ~{batches_per_epoch:,}")
    
    # Time estimation
    print(f"\n⏱️  ОЦЕНКА ВРЕМЕНИ ОБУЧЕНИЯ:")
    print("-" * 80)
    
    # CPU estimation (based on typical LSTM performance)
    # LSTM на CPU: ~0.2-0.5 секунды на batch для модели такого размера
    time_per_batch_cpu = 0.3  # секунды (консервативная оценка)
    time_per_epoch_cpu = batches_per_epoch * time_per_batch_cpu
    total_time_cpu = time_per_epoch_cpu * epochs
    
    print(f"\n💻 На CPU:")
    print(f"  Время на batch: ~{time_per_batch_cpu:.2f} секунд")
    print(f"  Время на эпоху: ~{time_per_epoch_cpu/60:.1f} минут (~{time_per_epoch_cpu/3600:.2f} часов)")
    print(f"  Общее время ({epochs} эпох): ~{total_time_cpu/3600:.1f} часов (~{total_time_cpu/3600/24:.2f} дней)")
    
    # GPU estimation
    if has_gpu:
        # GPU ускоряет LSTM примерно в 15-50 раз в зависимости от:
        # - размера batch (больше batch = больше ускорение)
        # - модели GPU
        # - размера модели
        speedup_gpu = 25  # средний прирост для современной GPU
        time_per_batch_gpu = time_per_batch_cpu / speedup_gpu
        time_per_epoch_gpu = batches_per_epoch * time_per_batch_gpu
        total_time_gpu = time_per_epoch_gpu * epochs
        
        print(f"\n🚀 На GPU:")
        print(f"  Ускорение: ~{speedup_gpu}x")
        print(f"  Время на batch: ~{time_per_batch_gpu:.3f} секунд")
        print(f"  Время на эпоху: ~{time_per_epoch_gpu/60:.1f} минут (~{time_per_epoch_gpu/3600:.2f} часов)")
        print(f"  Общее время ({epochs} эпох): ~{total_time_gpu/3600:.1f} часов (~{total_time_gpu/3600/24:.2f} дней)")
        
        print(f"\n📈 Прирост производительности:")
        print(f"  Экономия времени: ~{total_time_cpu - total_time_gpu:.1f} часов")
        print(f"  Ускорение: {total_time_cpu/total_time_gpu:.1f}x")
    else:
        print(f"\n⚠️  GPU недоступен")
        print(f"  Рекомендуется использовать GPU для ускорения в 15-50 раз")
    
    # Optimized configurations
    print(f"\n💡 РЕКОМЕНДАЦИИ ДЛЯ УСКОРЕНИЯ:")
    print("-" * 80)
    
    print(f"\n1. Для быстрого тестирования:")
    print(f"   - Данные: limit=2000-5000 записей")
    print(f"   - Lookback: 30 (вместо 60)")
    print(f"   - LSTM units: [64, 32] (вместо [128, 64])")
    print(f"   - Epochs: 5-10")
    print(f"   - Batch size: 64")
    print(f"   - Ожидаемое время: ~10-30 минут на CPU")
    
    print(f"\n2. Для production обучения:")
    print(f"   - Данные: все ({data_count:,} записей)")
    print(f"   - Lookback: 60")
    print(f"   - LSTM units: [128, 64]")
    print(f"   - Epochs: 50-100")
    print(f"   - Batch size: 32-64")
    if has_gpu:
        print(f"   - Ожидаемое время на GPU: ~{total_time_gpu/2/3600:.1f}-{total_time_gpu/3600:.1f} часов")
    print(f"   - Ожидаемое время на CPU: ~{total_time_cpu/2/3600:.1f}-{total_time_cpu/3600:.1f} часов")
    
    print(f"\n3. Оптимизации:")
    print(f"   - Используйте GPU если доступен (ускорение 15-50x)")
    print(f"   - Увеличьте batch_size до 64-128 (быстрее, но больше памяти)")
    print(f"   - Используйте early stopping (патience=10-15)")
    print(f"   - Рассмотрите уменьшение lookback до 30-40 для ускорения")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
