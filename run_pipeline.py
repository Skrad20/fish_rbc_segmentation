"""
Запуск полного пайплайна CV-baseline сегментации и измерений.

Использование:
    python run_pipeline.py                              # все изображения
    python run_pipeline.py --image data/raw/image.jpg   # одно изображение
    python run_pipeline.py --scale 0.25                 # с масштабом мкм/px
    python run_pipeline.py --debug                      # с debug-визуализацией
"""

import os
import sys
import argparse
import numpy as np

# Добавляем корень проекта в path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.segmentation import FishRBCSegmenter
from src.measurement import (
    measure_all_cells,
    measurements_to_dataframe,
    compute_statistics,
    print_statistics,
)
from src.visualize import (
    plot_segmentation_result,
    plot_measurements_histograms,
    plot_debug_images,
    plot_size_scatter,
)
from src.utils import load_image, list_images


def process_single_image(
    image_path: str,
    output_dir: str = "results",
    scale_um_per_px: float = None,
    debug: bool = False,
    **segmenter_kwargs,
) -> tuple:
    """
    Обработать одно изображение: сегментация + измерения + визуализация.

    Returns:
        (labels, measurements, df) — маска, измерения, DataFrame
    """
    basename = os.path.splitext(os.path.basename(image_path))[0]
    print(f"\n{'='*60}")
    print(f"Обработка: {basename}")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    # Загрузка
    image = load_image(image_path)
    print(f"  Размер: {image.shape[1]}×{image.shape[0]} px")

    # Сегментация
    segmenter = FishRBCSegmenter(debug=debug, **segmenter_kwargs)
    labels = segmenter.segment(image)
    n_cells = labels.max()
    print(f"  Найдено клеток: {n_cells}")

    if n_cells == 0:
        print("  [!] Клетки не найдены. Попробуйте настроить параметры.")
        return labels, [], None

    # Ядра для дополнительных измерений
    nuclei = segmenter._debug_images.get("nuclei_mask") if debug else None

    # Измерения
    measurements = measure_all_cells(labels, nuclei, scale_um_per_px)
    df = measurements_to_dataframe(measurements)
    print(f"  Измерено клеток: {len(measurements)}")

    # Сохранение CSV
    csv_path = os.path.join(output_dir, f"{basename}_measurements.csv")
    df.to_csv(csv_path, index=False)
    print(f"  [✓] Измерения: {csv_path}")

    # Сохранение маски
    mask_path = os.path.join(output_dir, f"{basename}_labels.npy")
    np.save(mask_path, labels)

    # Визуализация
    plot_segmentation_result(
        image, labels, measurements,
        save_path=os.path.join(output_dir, f"{basename}_segmentation.png"),
        title=basename,
    )

    plot_measurements_histograms(
        measurements,
        save_path=os.path.join(output_dir, f"{basename}_histograms.png"),
        title=f"Распределение размеров: {basename}",
    )

    plot_size_scatter(
        measurements,
        save_path=os.path.join(output_dir, f"{basename}_scatter.png"),
        title=f"Major vs Minor Axis: {basename}",
    )

    # Debug визуализация
    if debug:
        debug_images = segmenter.get_debug_images()
        plot_debug_images(
            debug_images,
            save_path=os.path.join(output_dir, f"{basename}_debug.png"),
        )

    # Статистика
    stats = compute_statistics(df)
    print_statistics(stats)

    return labels, measurements, df


def main():
    parser = argparse.ArgumentParser(
        description="Сегментация и измерение эритроцитов рыб"
    )
    parser.add_argument("--image", type=str, help="Путь к одному изображению")
    parser.add_argument("--images_dir", type=str, default="data/raw",
                        help="Папка с изображениями (по умолчанию data/raw/)")
    parser.add_argument("--output", type=str, default="results",
                        help="Папка для результатов")
    parser.add_argument("--scale", type=float, default=None,
                        help="Масштаб: мкм/пиксель")
    parser.add_argument("--debug", action="store_true",
                        help="Сохранять промежуточные этапы")

    # Параметры сегментации
    parser.add_argument("--min-area", type=int, default=800,
                        help="Мин. площадь клетки (px²)")
    parser.add_argument("--max-area", type=int, default=30000,
                        help="Макс. площадь клетки (px²)")
    args = parser.parse_args()

    segmenter_kwargs = {
        "min_cell_area": args.min_area,
        "max_cell_area": args.max_area,
    }

    all_measurements = []

    if args.image:
        # Одно изображение
        _, measurements, _ = process_single_image(
            args.image, args.output, args.scale, args.debug, **segmenter_kwargs
        )
        all_measurements.extend(measurements)
    else:
        # Все изображения в папке
        image_paths = list_images(args.images_dir)
        if not image_paths:
            print(f"Изображения не найдены в {args.images_dir}")
            return

        print(f"Найдено {len(image_paths)} изображений")

        for path in image_paths:
            _, measurements, _ = process_single_image(
                path, args.output, args.scale, args.debug, **segmenter_kwargs
            )
            all_measurements.extend(measurements)

    # Общая статистика
    if len(all_measurements) > 0:
        print(f"\n{'='*60}")
        print(f"ОБЩАЯ СТАТИСТИКА ({len(all_measurements)} клеток)")
        print(f"{'='*60}")
        df_all = measurements_to_dataframe(all_measurements)
        df_all.to_csv(os.path.join(args.output, "all_measurements.csv"), index=False)
        stats = compute_statistics(df_all)
        print_statistics(stats)

        plot_measurements_histograms(
            all_measurements,
            save_path=os.path.join(args.output, "all_histograms.png"),
            title=f"Все изображения ({len(all_measurements)} клеток)",
        )


if __name__ == "__main__":
    main()
