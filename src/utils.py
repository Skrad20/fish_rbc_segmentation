"""Утилиты для проекта сегментации эритроцитов рыб."""

import os
import glob
import numpy as np
import cv2


def load_image(path: str, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    """Загрузка изображения. Поддержка кириллицы в путях."""
    # cv2.imread не работает с Unicode-путями на Windows
    # Используем numpy + imdecode как workaround
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, flags)
    except Exception:
        img = None

    if img is None:
        raise FileNotFoundError(f"Не удалось загрузить изображение: {path}")
    return img


def save_image(path: str, img: np.ndarray):
    """Сохранение изображения. Поддержка кириллицы в путях."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ext = os.path.splitext(path)[1]
    if not ext:
        ext = ".png"
    success, buf = cv2.imencode(ext, img)
    if success:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
    else:
        raise IOError(f"Не удалось сохранить изображение: {path}")


def list_images(directory: str, extensions=("jpg", "jpeg", "png", "tif", "tiff")) -> list:
    """Получить список изображений в директории. Поддержка кириллицы."""
    ext_set = set()
    for ext in extensions:
        ext_set.add(f".{ext.lower()}")

    files = []
    try:
        for name in os.listdir(directory):
            if os.path.splitext(name)[1].lower() in ext_set:
                files.append(os.path.join(directory, name))
    except OSError as e:
        print(f"  [!] Ошибка чтения директории {directory}: {e}")

    return sorted(files)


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
