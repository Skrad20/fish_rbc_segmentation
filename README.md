# Fish RBC Segmentation & Measurement

Проект для instance segmentation и измерения линейных размеров эритроцитов рыб
на микроскопических снимках мазков крови (40×).

## Структура проекта

```
fish_rbc_segmentation/
├── src/
│   ├── segmentation.py       # Основной пайплайн сегментации (CV baseline)
│   ├── measurement.py         # Измерение размеров эритроцитов
│   ├── annotation_tool.py     # Инструмент для разметки (создание масок)
│   ├── train_cellpose.py      # Обучение ML-модели (Cellpose fine-tune)
│   ├── predict_ml.py          # Инференс ML-модели
│   ├── visualize.py           # Визуализация результатов
│   └── utils.py               # Утилиты
├── data/
│   ├── raw/                   # Исходные изображения
│   ├── masks/                 # Маски (output сегментации)
│   └── annotations/           # Ручная разметка для обучения
├── results/                   # Результаты анализа
├── models/                    # Обученные модели
├── run_pipeline.py            # Запуск полного пайплайна
└── requirements.txt
```

## Быстрый старт

```bash
pip install -r requirements.txt

# 1. Запустить CV-baseline сегментацию на всех изображениях
python run_pipeline.py

# 2. Запустить разметку для обучения ML-модели
python -m src.annotation_tool --image data/raw/your_image.jpg

# 3. Обучить Cellpose-модель на размеченных данных
python -m src.train_cellpose --data data/annotations --epochs 100

# 4. Запустить ML-инференс
python -m src.predict_ml --model models/cellpose_fish_rbc --image data/raw/
```

## Пайплайн CV-baseline

1. **Предобработка**: коррекция освещения, фильтрация шума
2. **Сегментация ядер**: выделение ядер по цветовому каналу (синий)
3. **Сегментация клеток**: адаптивная пороговая обработка + морфологические операции
4. **Разделение слипшихся**: Watershed с маркерами от ядер
5. **Измерение**: аппроксимация эллипсом → большая/малая оси, площадь, эксцентриситет

## Измеряемые параметры

| Параметр | Описание |
|----------|----------|
| major_axis | Большая ось эллипса (px) |
| minor_axis | Малая ось эллипса (px) |
| area | Площадь клетки (px²) |
| perimeter | Периметр (px) |
| eccentricity | Эксцентриситет (0=круг, 1=линия) |
| orientation | Угол ориентации (рад) |
| solidity | Выпуклость формы |
| nucleus_area | Площадь ядра (px²) |

## Масштабирование

Размеры по умолчанию в пикселях. Для перевода в мкм задайте `--scale`:
```bash
python run_pipeline.py --scale 0.25  # если 1 px = 0.25 мкм
```
