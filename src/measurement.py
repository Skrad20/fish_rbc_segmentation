"""
Измерение линейных размеров эритроцитов.

Для каждого сегментированного эритроцита вычисляет:
- Большую и малую оси аппроксимирующего эллипса
- Площадь, периметр
- Эксцентриситет, ориентацию
- Площадь ядра (если доступна маска ядер)
- Соотношение осей (aspect ratio)
"""

import numpy as np
import cv2
from skimage import measure
from typing import Optional
import pandas as pd


def measure_single_cell(
    label_mask: np.ndarray,
    label_id: int,
    nucleus_mask: Optional[np.ndarray] = None,
    scale_um_per_px: Optional[float] = None,
) -> dict:
    """
    Измерить один эритроцит.

    Args:
        label_mask: маска меток (instance segmentation)
        label_id: ID клетки
        nucleus_mask: бинарная маска ядер (optional)
        scale_um_per_px: масштаб мкм/пиксель (optional)

    Returns:
        dict с измерениями
    """
    cell_mask = (label_mask == label_id).astype(np.uint8)

    # regionprops
    props = measure.regionprops(cell_mask)[0]

    # Аппроксимация эллипсом через OpenCV
    contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ellipse_data = None
    if len(contours) > 0 and len(contours[0]) >= 5:
        ellipse = cv2.fitEllipse(contours[0])
        ellipse_data = ellipse
        # fitEllipse возвращает ((cx,cy), (width,height), angle)
        # width и height — это ПОЛНЫЕ оси (диаметры), не полуоси
        cv_major = max(ellipse[1])
        cv_minor = min(ellipse[1])
    else:
        cv_major = props.major_axis_length
        cv_minor = props.minor_axis_length

    result = {
        "label_id": label_id,
        "centroid_y": props.centroid[0],
        "centroid_x": props.centroid[1],
        "major_axis": cv_major,
        "minor_axis": cv_minor,
        "aspect_ratio": cv_major / cv_minor if cv_minor > 0 else 0,
        "area": props.area,
        "perimeter": props.perimeter,
        "eccentricity": props.eccentricity,
        "orientation": props.orientation,
        "solidity": props.solidity,
        "extent": props.extent,
        "bbox": props.bbox,
        "ellipse": ellipse_data,
        "unit": "px",
    }

    # Площадь ядра
    if nucleus_mask is not None:
        nucleus_in_cell = nucleus_mask & cell_mask
        result["nucleus_area"] = int(nucleus_in_cell.sum() / 255) if nucleus_in_cell.max() > 1 else int(nucleus_in_cell.sum())
        result["nucleus_ratio"] = result["nucleus_area"] / result["area"] if result["area"] > 0 else 0
    else:
        result["nucleus_area"] = None
        result["nucleus_ratio"] = None

    # Перевод в мкм если задан масштаб
    if scale_um_per_px is not None:
        result["major_axis_um"] = cv_major * scale_um_per_px
        result["minor_axis_um"] = cv_minor * scale_um_per_px
        result["area_um2"] = props.area * (scale_um_per_px ** 2)
        result["perimeter_um"] = props.perimeter * scale_um_per_px
        result["unit"] = "um"

    return result


def measure_all_cells(
    labels: np.ndarray,
    nucleus_mask: Optional[np.ndarray] = None,
    scale_um_per_px: Optional[float] = None,
) -> list:
    """
    Измерить все сегментированные эритроциты.

    Returns:
        list of dicts с измерениями каждой клетки
    """
    measurements = []
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels > 0]  # убираем фон

    for label_id in unique_labels:
        try:
            m = measure_single_cell(labels, label_id, nucleus_mask, scale_um_per_px)
            measurements.append(m)
        except Exception as e:
            print(f"  [!] Ошибка измерения клетки {label_id}: {e}")

    return measurements


def measurements_to_dataframe(measurements: list) -> pd.DataFrame:
    """Преобразовать список измерений в DataFrame."""
    records = []
    for m in measurements:
        record = {k: v for k, v in m.items() if k not in ("bbox", "ellipse")}
        records.append(record)

    df = pd.DataFrame(records)
    return df


def compute_statistics(df: pd.DataFrame) -> dict:
    """Вычислить статистику по всем клеткам."""
    cols = ["major_axis", "minor_axis", "area", "perimeter",
            "eccentricity", "aspect_ratio", "solidity"]

    # Добавляем мкм-колонки если есть
    for col in ["major_axis_um", "minor_axis_um", "area_um2", "perimeter_um"]:
        if col in df.columns:
            cols.append(col)

    stats = {}
    for col in cols:
        if col in df.columns:
            values = df[col].dropna()
            stats[col] = {
                "count": len(values),
                "mean": values.mean(),
                "std": values.std(),
                "min": values.min(),
                "max": values.max(),
                "median": values.median(),
                "q25": values.quantile(0.25),
                "q75": values.quantile(0.75),
            }

    return stats


def print_statistics(stats: dict):
    """Напечатать статистику в удобном формате."""
    print("\n" + "=" * 70)
    print("СТАТИСТИКА ИЗМЕРЕНИЙ ЭРИТРОЦИТОВ")
    print("=" * 70)

    for param, values in stats.items():
        print(f"\n  {param}:")
        print(f"    N = {values['count']}")
        print(f"    Mean ± Std = {values['mean']:.1f} ± {values['std']:.1f}")
        print(f"    Median [Q25-Q75] = {values['median']:.1f} [{values['q25']:.1f} - {values['q75']:.1f}]")
        print(f"    Range = [{values['min']:.1f} - {values['max']:.1f}]")
