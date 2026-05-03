"""
Запуск полного пайплайна: сегментация клеток + ядер, измерения, визуализация.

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
    plot_cell_nucleus_comparison,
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
    Обработать одно изображение: сегментация клеток+ядер, измерения, визуализация.

    Returns:
        (cell_labels, nucleus_labels, measurements, df)
    """
    basename = os.path.splitext(os.path.basename(image_path))[0]
    print(f"\n{'='*60}")
    print(f"Обработка: {basename}")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    # Загрузка
    image = load_image(image_path)
    print(f"  Размер: {image.shape[1]}×{image.shape[0]} px")

    # Сегментация (клетки + ядра + маппинг)
    segmenter = FishRBCSegmenter(debug=debug, **segmenter_kwargs)
    cell_labels, nucleus_labels, cell_to_nuclei = segmenter.segment(image)

    n_cells = cell_labels.max()
    n_nuclei = nucleus_labels.max()
    n_matched = sum(1 for v in cell_to_nuclei.values() if v)
    print(f"  Клеток: {n_cells}")
    print(f"  Ядер: {n_nuclei}")
    print(f"  Клеток с ядром: {n_matched}")

    if n_cells == 0:
        print("  [!] Клетки не найдены. Попробуйте настроить параметры.")
        return cell_labels, nucleus_labels, [], None

    # Измерения (клетки + ядра + соотношения)
    source_filename = os.path.basename(image_path)
    measurements = measure_all_cells(
        cell_labels, nucleus_labels, cell_to_nuclei, scale_um_per_px,
        source_file=source_filename,
    )
    df = measurements_to_dataframe(measurements)
    print(f"  Измерено клеток: {len(measurements)}")

    n_with_nuc = df["nucleus_area"].notna().sum()
    print(f"  Клеток с измеренным ядром: {n_with_nuc}")

    # Сохранение CSV
    csv_path = os.path.join(output_dir, f"{basename}_measurements.csv")
    df.to_csv(csv_path, index=False)
    print(f"  [✓] Измерения: {csv_path}")

    # Сохранение масок
    np.save(os.path.join(output_dir, f"{basename}_cell_labels.npy"), cell_labels)
    np.save(os.path.join(output_dir, f"{basename}_nucleus_labels.npy"), nucleus_labels)

    # Визуализация
    plot_segmentation_result(
        image, cell_labels, nucleus_labels, measurements,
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

    plot_cell_nucleus_comparison(
        measurements,
        save_path=os.path.join(output_dir, f"{basename}_cell_vs_nucleus.png"),
        title=f"Клетка vs Ядро: {basename}",
    )

    # Debug
    if debug:
        debug_images = segmenter.get_debug_images()
        plot_debug_images(
            debug_images,
            save_path=os.path.join(output_dir, f"{basename}_debug.png"),
        )

    # Статистика
    stats = compute_statistics(df)
    print_statistics(stats)

    return cell_labels, nucleus_labels, measurements, df


def main():
    parser = argparse.ArgumentParser(
        description="Сегментация и измерение эритроцитов и ядер рыб"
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
        _, _, measurements, _ = process_single_image(
            args.image, args.output, args.scale, args.debug, **segmenter_kwargs
        )
        all_measurements.extend(measurements)
    else:
        image_paths = list_images(args.images_dir)
        if not image_paths:
            print(f"Изображения не найдены в {args.images_dir}")
            return

        print(f"Найдено {len(image_paths)} изображений")

        for path in image_paths:
            _, _, measurements, _ = process_single_image(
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

        plot_cell_nucleus_comparison(
            all_measurements,
            save_path=os.path.join(args.output, "all_cell_vs_nucleus.png"),
            title=f"Все изображения: клетка vs ядро",
        )


if __name__ == "__main__":
    main()
