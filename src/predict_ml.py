"""
Инференс обученной ML-модели для сегментации.

Использование:
    python -m src.predict_ml --model models/cellpose_fish_rbc --image data/raw/image.jpg
    python -m src.predict_ml --model models/cellpose_fish_rbc --images_dir data/raw/
"""

import os
import argparse
import numpy as np
import cv2

from .measurement import measure_all_cells, measurements_to_dataframe, compute_statistics, print_statistics
from .visualize import plot_segmentation_result, plot_measurements_histograms
from .utils import load_image, list_images


def predict_cellpose(
    image_path: str,
    model_path: str,
    channels: list = None,
    diameter: float = None,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
) -> np.ndarray:
    """
    Сегментация с помощью обученной Cellpose модели.
    """
    try:
        from cellpose import models
    except ImportError:
        print("Cellpose не установлен: pip install cellpose")
        return None

    if channels is None:
        channels = [0, 0]

    model = models.CellposeModel(pretrained_model=model_path, gpu=True)
    image = load_image(image_path)

    masks, flows, styles = model.eval(
        image,
        channels=channels,
        diameter=diameter,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
    )

    return masks


def predict_stardist(
    image_path: str,
    model_dir: str,
    model_name: str = "stardist_fish_rbc",
    prob_thresh: float = None,
    nms_thresh: float = None,
) -> np.ndarray:
    """Сегментация с помощью StarDist модели."""
    try:
        from stardist.models import StarDist2D
        from csbdeep.utils import normalize
    except ImportError:
        print("StarDist не установлен: pip install stardist tensorflow")
        return None

    model = StarDist2D(None, name=model_name, basedir=model_dir)

    image = load_image(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_norm = normalize(image_rgb, 1, 99.8)

    kwargs = {}
    if prob_thresh is not None:
        kwargs["prob_thresh"] = prob_thresh
    if nms_thresh is not None:
        kwargs["nms_thresh"] = nms_thresh

    labels, details = model.predict_instances(image_norm, **kwargs)
    return labels


def predict_and_measure(
    image_path: str,
    model_path: str,
    model_type: str = "cellpose",
    output_dir: str = "results",
    scale_um_per_px: float = None,
):
    """Полный пайплайн: инференс + измерения + визуализация."""
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(image_path))[0]

    print(f"\nОбработка: {basename}")

    # Инференс
    if model_type == "cellpose":
        labels = predict_cellpose(image_path, model_path)
    elif model_type == "stardist":
        labels = predict_stardist(image_path, os.path.dirname(model_path),
                                  os.path.basename(model_path))
    else:
        raise ValueError(f"Неизвестный тип модели: {model_type}")

    if labels is None:
        return

    print(f"  Найдено клеток: {labels.max()}")

    # Измерения
    measurements = measure_all_cells(labels, scale_um_per_px=scale_um_per_px)
    df = measurements_to_dataframe(measurements)
    csv_path = os.path.join(output_dir, f"{basename}_measurements_ml.csv")
    df.to_csv(csv_path, index=False)

    # Визуализация
    image = load_image(image_path)
    plot_segmentation_result(
        image, labels, measurements,
        save_path=os.path.join(output_dir, f"{basename}_segmentation_ml.png"),
        title=f"ML Segmentation: {basename}",
    )

    return labels, measurements


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Путь к модели")
    parser.add_argument("--type", type=str, default="cellpose",
                        choices=["cellpose", "stardist"])
    parser.add_argument("--image", type=str, help="Одно изображение")
    parser.add_argument("--images_dir", type=str, help="Папка с изображениями")
    parser.add_argument("--output", type=str, default="results")
    parser.add_argument("--scale", type=float, default=None, help="мкм/пиксель")

    args = parser.parse_args()

    if args.image:
        predict_and_measure(args.image, args.model, args.type, args.output, args.scale)
    elif args.images_dir:
        for path in list_images(args.images_dir):
            predict_and_measure(path, args.model, args.type, args.output, args.scale)
