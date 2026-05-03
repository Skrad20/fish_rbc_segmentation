"""
Измерение линейных размеров эритроцитов и их ядер.

Для каждого эритроцита вычисляет:
- Клетка: большая/малая оси, площадь, периметр, эксцентриситет
- Ядро: большая/малая оси, площадь, периметр, эксцентриситет
- Соотношения: ядерно-цитоплазматическое отношение (NCR), смещение ядра
"""

import numpy as np
import cv2
from skimage import measure
from typing import Optional
import pandas as pd


def _fit_ellipse(binary_mask: np.ndarray) -> tuple:
    """
    Аппроксимация эллипсом.
    Returns: (ellipse_data, major_axis, minor_axis) или (None, skimage_major, skimage_minor)
    """
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) > 0:
        # Берём самый большой контур
        contour = max(contours, key=cv2.contourArea)
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            major = max(ellipse[1])
            minor = min(ellipse[1])
            return ellipse, major, minor

    # Fallback на skimage regionprops
    props = measure.regionprops(binary_mask.astype(int))
    if props:
        return None, props[0].major_axis_length, props[0].minor_axis_length
    return None, 0, 0


def measure_single_cell(
    cell_labels: np.ndarray,
    cell_id: int,
    nucleus_labels: Optional[np.ndarray] = None,
    cell_to_nuclei: Optional[dict] = None,
    scale_um_per_px: Optional[float] = None,
) -> dict:
    """
    Измерить один эритроцит и его ядро(а).

    Args:
        cell_labels: instance маска клеток
        cell_id: ID клетки
        nucleus_labels: instance маска ядер
        cell_to_nuclei: маппинг {cell_id: [nucleus_id, ...]}
        scale_um_per_px: масштаб мкм/пиксель
    """
    cell_mask = (cell_labels == cell_id).astype(np.uint8)
    cell_props = measure.regionprops(cell_mask)[0]
    cell_ellipse, cell_major, cell_minor = _fit_ellipse(cell_mask)

    result = {
        "cell_id": cell_id,
        "cell_centroid_y": cell_props.centroid[0],
        "cell_centroid_x": cell_props.centroid[1],
        "cell_major_axis": cell_major,
        "cell_minor_axis": cell_minor,
        "cell_aspect_ratio": cell_major / cell_minor if cell_minor > 0 else 0,
        "cell_area": cell_props.area,
        "cell_perimeter": cell_props.perimeter,
        "cell_eccentricity": cell_props.eccentricity,
        "cell_orientation": cell_props.orientation,
        "cell_solidity": cell_props.solidity,
        "cell_extent": cell_props.extent,
        "cell_ellipse": cell_ellipse,
        "unit": "px",
    }

    # --- Измерения ядра ---
    nuc_ids = []
    if cell_to_nuclei is not None:
        nuc_ids = cell_to_nuclei.get(cell_id, [])

    if nucleus_labels is not None and len(nuc_ids) > 0:
        # Объединённая маска всех ядер внутри этой клетки
        combined_nuc_mask = np.zeros_like(cell_mask)
        for nid in nuc_ids:
            combined_nuc_mask |= (nucleus_labels == nid).astype(np.uint8)

        # Ограничиваем ядро границами клетки
        combined_nuc_mask = combined_nuc_mask & cell_mask
        nuc_area_total = int(combined_nuc_mask.sum())

        if nuc_area_total > 0:
            nuc_props = measure.regionprops(combined_nuc_mask.astype(int))

            if nuc_props:
                nuc_p = nuc_props[0]
                nuc_ellipse, nuc_major, nuc_minor = _fit_ellipse(combined_nuc_mask)

                result["nucleus_id"] = nuc_ids[0] if len(nuc_ids) == 1 else nuc_ids
                result["nucleus_count"] = len(nuc_ids)
                result["nucleus_centroid_y"] = nuc_p.centroid[0]
                result["nucleus_centroid_x"] = nuc_p.centroid[1]
                result["nucleus_major_axis"] = nuc_major
                result["nucleus_minor_axis"] = nuc_minor
                result["nucleus_aspect_ratio"] = (
                    nuc_major / nuc_minor if nuc_minor > 0 else 0
                )
                result["nucleus_area"] = nuc_p.area
                result["nucleus_perimeter"] = nuc_p.perimeter
                result["nucleus_eccentricity"] = nuc_p.eccentricity
                result["nucleus_orientation"] = nuc_p.orientation
                result["nucleus_solidity"] = nuc_p.solidity
                result["nucleus_ellipse"] = nuc_ellipse

                # Соотношения ядро/клетка
                result["ncr"] = nuc_p.area / cell_props.area  # nuclear-cytoplasmic ratio
                result["nucleus_major_ratio"] = nuc_major / cell_major if cell_major > 0 else 0
                result["nucleus_minor_ratio"] = nuc_minor / cell_minor if cell_minor > 0 else 0

                # Смещение ядра от центра клетки (в px)
                dy = nuc_p.centroid[0] - cell_props.centroid[0]
                dx = nuc_p.centroid[1] - cell_props.centroid[1]
                result["nucleus_offset"] = np.sqrt(dy ** 2 + dx ** 2)
                # Нормализованное смещение (0 = в центре, 1 = на краю)
                half_major = cell_major / 2 if cell_major > 0 else 1
                result["nucleus_offset_norm"] = result["nucleus_offset"] / half_major
            else:
                _fill_empty_nucleus(result)
        else:
            _fill_empty_nucleus(result)
    else:
        _fill_empty_nucleus(result)

    # Перевод в мкм
    if scale_um_per_px is not None:
        s = scale_um_per_px
        s2 = s ** 2
        result["cell_major_axis_um"] = cell_major * s
        result["cell_minor_axis_um"] = cell_minor * s
        result["cell_area_um2"] = cell_props.area * s2
        result["cell_perimeter_um"] = cell_props.perimeter * s

        if result.get("nucleus_area") is not None:
            result["nucleus_major_axis_um"] = result["nucleus_major_axis"] * s
            result["nucleus_minor_axis_um"] = result["nucleus_minor_axis"] * s
            result["nucleus_area_um2"] = result["nucleus_area"] * s2
            result["nucleus_perimeter_um"] = result["nucleus_perimeter"] * s
            result["nucleus_offset_um"] = result["nucleus_offset"] * s

        result["unit"] = "um"

    return result


def _fill_empty_nucleus(result: dict):
    """Заполнить поля ядра пустыми значениями."""
    for key in [
        "nucleus_id", "nucleus_count",
        "nucleus_centroid_y", "nucleus_centroid_x",
        "nucleus_major_axis", "nucleus_minor_axis", "nucleus_aspect_ratio",
        "nucleus_area", "nucleus_perimeter",
        "nucleus_eccentricity", "nucleus_orientation", "nucleus_solidity",
        "ncr", "nucleus_major_ratio", "nucleus_minor_ratio",
        "nucleus_offset", "nucleus_offset_norm",
    ]:
        result[key] = None
    result["nucleus_ellipse"] = None


def measure_all_cells(
    cell_labels: np.ndarray,
    nucleus_labels: Optional[np.ndarray] = None,
    cell_to_nuclei: Optional[dict] = None,
    scale_um_per_px: Optional[float] = None,
    source_file: Optional[str] = None,
) -> list:
    """
    Измерить все сегментированные эритроциты и их ядра.

    Args:
        cell_labels: instance маска клеток
        nucleus_labels: instance маска ядер
        cell_to_nuclei: маппинг {cell_id: [nucleus_id, ...]}
        scale_um_per_px: масштаб мкм/пиксель
        source_file: имя исходного файла фотографии

    Returns:
        list of dicts
    """
    measurements = []
    unique_ids = np.unique(cell_labels)
    unique_ids = unique_ids[unique_ids > 0]

    for cell_id in unique_ids:
        try:
            m = measure_single_cell(
                cell_labels, cell_id,
                nucleus_labels, cell_to_nuclei,
                scale_um_per_px,
            )
            if source_file is not None:
                m["source_file"] = source_file
            measurements.append(m)
        except Exception as e:
            print(f"  [!] Ошибка измерения клетки {cell_id}: {e}")

    return measurements


def measurements_to_dataframe(measurements: list) -> pd.DataFrame:
    """Преобразовать список измерений в DataFrame."""
    records = []
    for m in measurements:
        record = {
            k: v for k, v in m.items()
            if k not in ("cell_ellipse", "nucleus_ellipse")
            and not (isinstance(v, list))  # nucleus_id может быть списком
        }
        # nucleus_id список → строка
        if isinstance(m.get("nucleus_id"), list):
            record["nucleus_id"] = ",".join(str(x) for x in m["nucleus_id"])
        records.append(record)

    df = pd.DataFrame(records)

    # source_file первой колонкой
    if "source_file" in df.columns:
        cols = ["source_file"] + [c for c in df.columns if c != "source_file"]
        df = df[cols]

    return df


def compute_statistics(df: pd.DataFrame) -> dict:
    """Вычислить статистику по всем клеткам и ядрам."""
    cols = [
        # Клетка
        "cell_major_axis", "cell_minor_axis", "cell_area", "cell_perimeter",
        "cell_eccentricity", "cell_aspect_ratio", "cell_solidity",
        # Ядро
        "nucleus_major_axis", "nucleus_minor_axis", "nucleus_area",
        "nucleus_perimeter", "nucleus_eccentricity", "nucleus_aspect_ratio",
        # Соотношения
        "ncr", "nucleus_major_ratio", "nucleus_minor_ratio",
        "nucleus_offset", "nucleus_offset_norm",
    ]

    # мкм-колонки
    for col in [
        "cell_major_axis_um", "cell_minor_axis_um", "cell_area_um2",
        "nucleus_major_axis_um", "nucleus_minor_axis_um", "nucleus_area_um2",
    ]:
        if col in df.columns:
            cols.append(col)

    stats = {}
    for col in cols:
        if col in df.columns:
            values = df[col].dropna()
            if len(values) == 0:
                continue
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
    """Напечатать статистику."""
    print("\n" + "=" * 70)
    print("СТАТИСТИКА ИЗМЕРЕНИЙ ЭРИТРОЦИТОВ И ЯДЕР")
    print("=" * 70)

    sections = {
        "КЛЕТКА": [k for k in stats if k.startswith("cell_")],
        "ЯДРО": [k for k in stats if k.startswith("nucleus_")],
        "СООТНОШЕНИЯ": [k for k in stats if k in (
            "ncr", "nucleus_major_ratio", "nucleus_minor_ratio",
            "nucleus_offset", "nucleus_offset_norm",
        )],
    }

    for section_name, keys in sections.items():
        if not keys:
            continue
        print(f"\n  --- {section_name} ---")
        for param in keys:
            v = stats[param]
            print(f"\n  {param}:")
            print(f"    N = {v['count']}")
            print(f"    Mean ± Std = {v['mean']:.2f} ± {v['std']:.2f}")
            print(f"    Median [Q25-Q75] = {v['median']:.2f} [{v['q25']:.2f} - {v['q75']:.2f}]")
            print(f"    Range = [{v['min']:.2f} - {v['max']:.2f}]")
