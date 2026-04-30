"""
Инструмент для создания обучающей разметки.

Генерирует маски из CV-baseline с возможностью ручной корректировки,
а также экспортирует в форматы для Cellpose и StarDist.

Использование:
    python -m src.annotation_tool --image path/to/image.jpg --output data/annotations/
"""

import os
import argparse
import json
import numpy as np
import cv2
from skimage import measure

from .segmentation import FishRBCSegmenter
from .utils import load_image, save_image, colormap_labels


def generate_initial_masks(image_path: str, **segmenter_kwargs) -> tuple:
    """
    Генерация начальных масок с помощью CV-baseline.
    Можно использовать как стартовую точку для ручной корректировки.
    """
    image = load_image(image_path)
    segmenter = FishRBCSegmenter(debug=True, **segmenter_kwargs)
    labels = segmenter.segment(image)
    nuclei = segmenter._debug_images.get("nuclei_mask", np.zeros_like(image[:, :, 0]))

    return labels, nuclei, segmenter


def export_cellpose_format(
    image_path: str,
    labels: np.ndarray,
    output_dir: str,
):
    """
    Экспорт в формат Cellpose.
    Cellpose ожидает:
    - изображение: image_name.png
    - маску: image_name_masks.png (16-bit, 0=фон, 1..N=объекты)
    """
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(image_path))[0]

    # Копируем изображение
    image = load_image(image_path)
    save_image(os.path.join(output_dir, f"{basename}.png"), image)

    # Сохраняем маску (16-bit для поддержки >255 объектов)
    mask_path = os.path.join(output_dir, f"{basename}_masks.png")
    labels_16 = labels.astype(np.uint16)
    cv2.imwrite(mask_path, labels_16)

    print(f"  [✓] Cellpose формат: {output_dir}/{basename}.[png|_masks.png]")


def export_stardist_format(
    image_path: str,
    labels: np.ndarray,
    output_dir: str,
):
    """
    Экспорт в формат StarDist.
    StarDist ожидает:
    - images/: папка с изображениями
    - masks/: папка с масками (тот же формат что Cellpose)
    """
    images_dir = os.path.join(output_dir, "images")
    masks_dir = os.path.join(output_dir, "masks")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    basename = os.path.splitext(os.path.basename(image_path))[0]

    image = load_image(image_path)
    save_image(os.path.join(images_dir, f"{basename}.png"), image)

    labels_16 = labels.astype(np.uint16)
    cv2.imwrite(os.path.join(masks_dir, f"{basename}.png"), labels_16)

    print(f"  [✓] StarDist формат: {output_dir}/[images|masks]/{basename}.png")


def export_coco_format(
    image_path: str,
    labels: np.ndarray,
    output_dir: str,
):
    """
    Экспорт в COCO JSON формат (для Mask R-CNN и др.).
    """
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(image_path))[0]

    image = load_image(image_path)
    h, w = image.shape[:2]

    annotations = []
    for label_id in range(1, labels.max() + 1):
        mask = (labels == label_id).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            continue

        # Полигон
        segmentation_poly = []
        for contour in contours:
            if len(contour) >= 3:
                poly = contour.flatten().tolist()
                segmentation_poly.append(poly)

        if not segmentation_poly:
            continue

        # Bounding box
        x, y, bw, bh = cv2.boundingRect(contours[0])

        annotations.append({
            "id": label_id,
            "image_id": 1,
            "category_id": 1,  # эритроцит
            "segmentation": segmentation_poly,
            "area": int(mask.sum()),
            "bbox": [x, y, bw, bh],
            "iscrowd": 0,
        })

    coco = {
        "images": [{
            "id": 1,
            "file_name": f"{basename}.jpg",
            "width": w,
            "height": h,
        }],
        "annotations": annotations,
        "categories": [{"id": 1, "name": "erythrocyte"}],
    }

    json_path = os.path.join(output_dir, f"{basename}_coco.json")
    with open(json_path, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"  [✓] COCO формат: {json_path}")


def create_annotation_overlay(
    image: np.ndarray,
    labels: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Создать полупрозрачный overlay для проверки качества разметки."""
    colored = colormap_labels(labels)
    colored_bgr = cv2.cvtColor(colored, cv2.COLOR_RGB2BGR)

    overlay = cv2.addWeighted(image, 1 - alpha, colored_bgr, alpha, 0)

    # Добавляем контуры
    for label_id in range(1, labels.max() + 1):
        mask = (labels == label_id).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 1)

    return overlay


def batch_generate_annotations(
    images_dir: str,
    output_dir: str,
    export_format: str = "cellpose",
    **segmenter_kwargs,
):
    """Пакетная генерация начальных аннотаций для всех изображений."""
    from .utils import list_images

    image_paths = list_images(images_dir)
    print(f"Найдено {len(image_paths)} изображений")

    for path in image_paths:
        print(f"\nОбработка: {os.path.basename(path)}")
        labels, nuclei, _ = generate_initial_masks(path, **segmenter_kwargs)
        print(f"  Найдено клеток: {labels.max()}")

        if export_format == "cellpose":
            export_cellpose_format(path, labels, output_dir)
        elif export_format == "stardist":
            export_stardist_format(path, labels, output_dir)
        elif export_format == "coco":
            export_coco_format(path, labels, output_dir)

        # Сохраняем overlay для визуальной проверки
        image = load_image(path)
        overlay = create_annotation_overlay(image, labels)
        basename = os.path.splitext(os.path.basename(path))[0]
        save_image(os.path.join(output_dir, f"{basename}_overlay.jpg"), overlay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Генерация разметки для обучения")
    parser.add_argument("--image", type=str, help="Путь к одному изображению")
    parser.add_argument("--images_dir", type=str, help="Папка с изображениями")
    parser.add_argument("--output", type=str, default="data/annotations/",
                        help="Папка для сохранения аннотаций")
    parser.add_argument("--format", type=str, default="cellpose",
                        choices=["cellpose", "stardist", "coco"],
                        help="Формат экспорта")

    args = parser.parse_args()

    if args.image:
        labels, nuclei, seg = generate_initial_masks(args.image)
        image = load_image(args.image)
        print(f"Найдено клеток: {labels.max()}")

        if args.format == "cellpose":
            export_cellpose_format(args.image, labels, args.output)
        elif args.format == "stardist":
            export_stardist_format(args.image, labels, args.output)
        elif args.format == "coco":
            export_coco_format(args.image, labels, args.output)

        overlay = create_annotation_overlay(image, labels)
        save_image(os.path.join(args.output, "overlay.jpg"), overlay)

    elif args.images_dir:
        batch_generate_annotations(args.images_dir, args.output, args.format)
