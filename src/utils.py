"""Утилиты для проекта сегментации эритроцитов рыб."""

import os
import glob
import numpy as np
import cv2


def load_image(path: str) -> np.ndarray:
    """Загрузка изображения в BGR формате."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Не удалось загрузить изображение: {path}")
    return img


def save_image(path: str, img: np.ndarray):
    """Сохранение изображения."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, img)


def list_images(directory: str, extensions=("jpg", "jpeg", "png", "tif", "tiff")) -> list:
    """Получить список изображений в директории."""
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(directory, f"*.{ext}")))
        files.extend(glob.glob(os.path.join(directory, f"*.{ext.upper()}")))
    return sorted(set(files))


def colormap_labels(labels: np.ndarray) -> np.ndarray:
    """Раскрасить маску меток в случайные цвета для визуализации."""
    n_labels = labels.max()
    if n_labels == 0:
        return np.zeros((*labels.shape, 3), dtype=np.uint8)

    np.random.seed(42)
    colors = np.random.randint(50, 255, size=(n_labels + 1, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # фон — чёрный

    colored = colors[labels]
    return colored


def overlay_contours(image: np.ndarray, labels: np.ndarray,
                     color=(0, 255, 0), thickness=2) -> np.ndarray:
    """Наложить контуры объектов на изображение."""
    overlay = image.copy()
    for label_id in range(1, labels.max() + 1):
        mask = (labels == label_id).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, thickness)
    return overlay


def overlay_ellipses(image: np.ndarray, measurements: list,
                     color=(255, 0, 0), thickness=2) -> np.ndarray:
    """Наложить аппроксимирующие эллипсы на изображение."""
    overlay = image.copy()
    for m in measurements:
        if m.get("ellipse") is not None:
            center = (int(m["centroid_x"]), int(m["centroid_y"]))
            axes = (int(m["major_axis"] / 2), int(m["minor_axis"] / 2))
            angle = np.degrees(m["orientation"])
            cv2.ellipse(overlay, center, axes, angle, 0, 360, color, thickness)
    return overlay


def px_to_um(value_px: float, scale_um_per_px: float) -> float:
    """Перевод пикселей в микрометры."""
    return value_px * scale_um_per_px


def area_px_to_um2(area_px: float, scale_um_per_px: float) -> float:
    """Перевод площади из px² в мкм²."""
    return area_px * (scale_um_per_px ** 2)
