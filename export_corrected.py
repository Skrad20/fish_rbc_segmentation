"""
Экспорт скорректированных .npy масок в формат для обучения.

Использование:
    # Структура файлов после коррекции в Napari:
    # results/Мазок-1-40Х-0001_labels_corrected.npy
    # results/Мазок-1-40Х-0004_labels_corrected.npy
    # ...

    # Экспорт в Cellpose формат:
    python export_corrected.py --raw data/raw --masks results --output data/annotations --format cellpose

    # Экспорт в StarDist формат:
    python export_corrected.py --raw data/raw --masks results --output data/annotations --format stardist

    # Экспорт в COCO формат:
    python export_corrected.py --raw data/raw --masks results --output data/annotations --format coco
"""

import os
import sys
import glob
import argparse
import numpy as np
import cv2
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.utils import load_image, save_image, colormap_labels


def find_matching_pairs(raw_dir: str, masks_dir: str) -> list:
    """
    Найти пары: исходное изображение + скорректированная маска.
    Ищет файлы *_labels_corrected.npy, сопоставляет с изображениями.
    """
    pairs = []

    # Все скорректированные маски
    npy_files = sorted(glob.glob(os.path.join(masks_dir, "*_labels_corrected.npy")))

    if not npy_files:
        # Fallback: попробовать обычные _labels.npy
        npy_files = sorted(glob.glob(os.path.join(masks_dir, "*_labels.npy")))
        if npy_files:
            print("[!] Скорректированные маски (*_corrected.npy) не найдены.")
            print("    Используются оригинальные маски (*_labels.npy).")
            print("    Если вы исправили маски в Napari, сохраните их как *_labels_corrected.npy")
            suffix = "_labels.npy"
        else:
            print("[!] Маски не найдены!")
            return []
    else:
        suffix = "_labels_corrected.npy"

    for npy_path in npy_files:
        # Извлекаем имя изображения: Мазок-1-40Х-0001_labels_corrected.npy → Мазок-1-40Х-0001
        basename = os.path.basename(npy_path).replace(suffix, "")

        # Ищем соответствующее изображение
        image_path = None
        for ext in ("jpg", "jpeg", "png", "tif", "tiff", "JPG", "JPEG", "PNG"):
            candidate = os.path.join(raw_dir, f"{basename}.{ext}")
            if os.path.exists(candidate):
                image_path = candidate
                break

        if image_path is None:
            print(f"  [!] Изображение не найдено для: {basename}")
            continue

        pairs.append((image_path, npy_path))
        labels = np.load(npy_path)
        n_cells = labels.max()
        print(f"  [+] {basename}: {n_cells} клеток")

    return pairs


def export_cellpose(pairs: list, output_dir: str):
    """
    Экспорт в формат Cellpose.
    Файлы: image.png + image_masks.png (16-bit)
    """
    os.makedirs(output_dir, exist_ok=True)

    for image_path, npy_path in pairs:
        basename = os.path.splitext(os.path.basename(image_path))[0]
        labels = np.load(npy_path)
        image = load_image(image_path)

        # Сохраняем изображение
        save_image(os.path.join(output_dir, f"{basename}.png"), image)

        # Сохраняем маску (16-bit для >255 объектов)
        save_image(
            os.path.join(output_dir, f"{basename}_masks.png"),
            labels.astype(np.uint16),
        )

        # Overlay для проверки
        colored = colormap_labels(labels)
        colored_bgr = cv2.cvtColor(colored, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(image, 0.6, colored_bgr, 0.4, 0)
        save_image(os.path.join(output_dir, f"{basename}_overlay.png"), overlay)

    print(f"\n[✓] Cellpose формат экспортирован в: {output_dir}/")
    print(f"    Файлы: *.png (изображения) + *_masks.png (маски)")
    print(f"\n    Для обучения запустите:")
    print(f"    python -m src.train_cellpose --data {output_dir} --epochs 100")


def export_stardist(pairs: list, output_dir: str):
    """
    Экспорт в формат StarDist.
    Структура: images/ + masks/
    """
    images_dir = os.path.join(output_dir, "images")
    masks_dir = os.path.join(output_dir, "masks")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    for image_path, npy_path in pairs:
        basename = os.path.splitext(os.path.basename(image_path))[0]
        labels = np.load(npy_path)
        image = load_image(image_path)

        save_image(os.path.join(images_dir, f"{basename}.png"), image)
        save_image(os.path.join(masks_dir, f"{basename}.png"), labels.astype(np.uint16))

    print(f"\n[✓] StarDist формат экспортирован в: {output_dir}/")
    print(f"    Структура: images/ + masks/")
    print(f"\n    Для обучения запустите:")
    print(f"    python -m src.train_cellpose --data {output_dir} --model stardist --epochs 100")


def export_coco(pairs: list, output_dir: str):
    """Экспорт в COCO JSON формат."""
    os.makedirs(output_dir, exist_ok=True)

    all_images = []
    all_annotations = []
    ann_id = 0

    for img_id, (image_path, npy_path) in enumerate(pairs, start=1):
        basename = os.path.splitext(os.path.basename(image_path))[0]
        labels = np.load(npy_path)
        image = load_image(image_path)
        h, w = image.shape[:2]

        # Копируем изображение
        save_image(os.path.join(output_dir, f"{basename}.jpg"), image)

        all_images.append({
            "id": img_id,
            "file_name": f"{basename}.jpg",
            "width": w,
            "height": h,
        })

        for label_id in range(1, labels.max() + 1):
            mask = (labels == label_id).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                continue

            segmentation_poly = []
            for c in contours:
                if len(c) >= 3:
                    segmentation_poly.append(c.flatten().tolist())

            if not segmentation_poly:
                continue

            x, y, bw, bh = cv2.boundingRect(contours[0])
            ann_id += 1

            all_annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "segmentation": segmentation_poly,
                "area": int(mask.sum()),
                "bbox": [x, y, bw, bh],
                "iscrowd": 0,
            })

    coco = {
        "images": all_images,
        "annotations": all_annotations,
        "categories": [{"id": 1, "name": "erythrocyte"}],
    }

    json_path = os.path.join(output_dir, "annotations.json")
    with open(json_path, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"\n[✓] COCO формат экспортирован в: {output_dir}/")
    print(f"    Аннотации: {json_path}")
    print(f"    Всего: {len(all_images)} изображений, {len(all_annotations)} объектов")


def main():
    parser = argparse.ArgumentParser(
        description="Экспорт скорректированных масок для обучения ML"
    )
    parser.add_argument(
        "--raw", type=str, default="data/raw",
        help="Папка с исходными изображениями",
    )
    parser.add_argument(
        "--masks", type=str, default="results",
        help="Папка с .npy масками (после коррекции в Napari)",
    )
    parser.add_argument(
        "--output", type=str, default="data/annotations",
        help="Папка для экспорта",
    )
    parser.add_argument(
        "--format", type=str, default="cellpose",
        choices=["cellpose", "stardist", "coco", "all"],
        help="Формат экспорта",
    )

    args = parser.parse_args()

    print("Поиск пар изображение + маска...")
    pairs = find_matching_pairs(args.raw, args.masks)

    if not pairs:
        print("\nНе найдено пар для экспорта.")
        print("Убедитесь, что:")
        print(f"  1. Исходные изображения в: {args.raw}/")
        print(f"  2. Скорректированные маски в: {args.masks}/ (имя: *_labels_corrected.npy)")
        return

    print(f"\nНайдено {len(pairs)} пар для экспорта")

    if args.format == "cellpose" or args.format == "all":
        export_cellpose(pairs, os.path.join(args.output, "cellpose") if args.format == "all" else args.output)

    if args.format == "stardist" or args.format == "all":
        export_stardist(pairs, os.path.join(args.output, "stardist") if args.format == "all" else args.output)

    if args.format == "coco" or args.format == "all":
        export_coco(pairs, os.path.join(args.output, "coco") if args.format == "all" else args.output)


if __name__ == "__main__":
    main()
