"""Визуализация результатов сегментации клеток и ядер."""

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from .utils import colormap_labels, overlay_contours


def plot_segmentation_result(
    image: np.ndarray,
    cell_labels: np.ndarray,
    nucleus_labels: np.ndarray,
    measurements: list,
    save_path: str = None,
    title: str = "",
    show_ids: bool = True,
    show_ellipses: bool = True,
):
    """
    Визуализация: оригинал | клетки+ядра маски | overlay с эллипсами.
    """
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 1. Оригинал
    axes[0].imshow(rgb)
    axes[0].set_title("Оригинал")
    axes[0].axis("off")

    # 2. Маски: клетки (цветные) + ядра (яркий overlay)
    colored_cells = colormap_labels(cell_labels)
    colored_nuclei = colormap_labels(nucleus_labels)
    # Ядра поверх клеток — белым/ярким
    nuc_mask = nucleus_labels > 0
    colored_cells[nuc_mask] = [255, 255, 255]
    axes[1].imshow(colored_cells)
    n_cells = cell_labels.max()
    n_nuclei = nucleus_labels.max()
    axes[1].set_title(f"Клеток: {n_cells}, Ядер: {n_nuclei}")
    axes[1].axis("off")

    # 3. Overlay: зелёные контуры клеток + синие контуры ядер + эллипсы
    overlay = overlay_contours(image, cell_labels, color=(0, 255, 0), thickness=2)
    overlay = overlay_contours(overlay, nucleus_labels, color=(255, 100, 0), thickness=2)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    axes[2].imshow(overlay_rgb)

    if show_ellipses and measurements:
        for m in measurements:
            # Эллипс клетки — красный пунктир
            el = m.get("cell_ellipse")
            if el is not None:
                axes[2].add_patch(Ellipse(
                    xy=(el[0][0], el[0][1]),
                    width=el[1][0], height=el[1][1], angle=el[2],
                    fill=False, edgecolor="red", linewidth=1.5, linestyle="--",
                ))

            # Эллипс ядра — жёлтый пунктир
            nel = m.get("nucleus_ellipse")
            if nel is not None:
                axes[2].add_patch(Ellipse(
                    xy=(nel[0][0], nel[0][1]),
                    width=nel[1][0], height=nel[1][1], angle=nel[2],
                    fill=False, edgecolor="yellow", linewidth=1.5, linestyle="--",
                ))

            if show_ids:
                axes[2].text(
                    m["cell_centroid_x"], m["cell_centroid_y"],
                    str(m["cell_id"]),
                    color="yellow", fontsize=6,
                    ha="center", va="center", fontweight="bold",
                )

    axes[2].set_title("Клетки (красн.) + Ядра (жёлт.)")
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [✓] Визуализация сохранена: {save_path}")
    plt.close(fig)


def plot_measurements_histograms(
    measurements: list,
    save_path: str = None,
    title: str = "",
):
    """Гистограммы: клетка (верхний ряд) + ядро (нижний ряд)."""
    import pandas as pd

    if not measurements:
        return

    df = pd.DataFrame(measurements)

    params = [
        # Верхний ряд — клетка
        ("cell_major_axis", "Клетка: большая ось (px)", "steelblue"),
        ("cell_minor_axis", "Клетка: малая ось (px)", "coral"),
        ("cell_area", "Клетка: площадь (px²)", "seagreen"),
        # Нижний ряд — ядро
        ("nucleus_major_axis", "Ядро: большая ось (px)", "mediumpurple"),
        ("nucleus_minor_axis", "Ядро: малая ось (px)", "indianred"),
        ("ncr", "Ядерно-цитопл. отношение", "goldenrod"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, (col, label, color) in enumerate(params):
        if col in df.columns:
            values = df[col].dropna()
            if len(values) == 0:
                axes[i].text(0.5, 0.5, "Нет данных", ha="center", va="center",
                             transform=axes[i].transAxes, fontsize=12)
                axes[i].set_xlabel(label)
                continue
            axes[i].hist(values, bins=25, color=color, edgecolor="black", alpha=0.7)
            axes[i].axvline(values.mean(), color="red", linestyle="--",
                           label=f"Mean={values.mean():.2f}")
            axes[i].axvline(values.median(), color="black", linestyle=":",
                           label=f"Median={values.median():.2f}")
            axes[i].set_xlabel(label)
            axes[i].set_ylabel("Количество")
            axes[i].legend(fontsize=8)

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [✓] Гистограммы сохранены: {save_path}")
    plt.close(fig)


def plot_debug_images(debug_images: dict, save_path: str = None):
    """Визуализация промежуточных этапов."""
    n = len(debug_images)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    if n == 1:
        axes = [axes]

    for ax, (name, img) in zip(axes, debug_images.items()):
        if img.ndim == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        elif img.max() > 1 and img.dtype in (np.int32, np.int64):
            ax.imshow(colormap_labels(img))
        else:
            ax.imshow(img, cmap="gray")
        ax.set_title(name)
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_size_scatter(
    measurements: list,
    save_path: str = None,
    title: str = "Scatter: Major vs Minor Axis",
):
    """Scatter plot клеток и ядер на одном графике."""
    if not measurements:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Клетки
    cell_major = [m["cell_major_axis"] for m in measurements]
    cell_minor = [m["cell_minor_axis"] for m in measurements]
    cell_ecc = [m["cell_eccentricity"] for m in measurements]

    sc1 = axes[0].scatter(cell_minor, cell_major, c=cell_ecc,
                          cmap="RdYlBu_r", alpha=0.7, edgecolors="black", s=40)
    plt.colorbar(sc1, ax=axes[0], label="Eccentricity")
    lim = max(max(cell_major), max(cell_minor)) * 1.1
    axes[0].plot([0, lim], [0, lim], "k--", alpha=0.3)
    axes[0].set_xlabel("Малая ось (px)")
    axes[0].set_ylabel("Большая ось (px)")
    axes[0].set_title("Клетки")
    axes[0].set_aspect("equal")

    # Ядра
    nuc_major = [m["nucleus_major_axis"] for m in measurements if m.get("nucleus_major_axis") is not None]
    nuc_minor = [m["nucleus_minor_axis"] for m in measurements if m.get("nucleus_minor_axis") is not None]
    nuc_ecc = [m["nucleus_eccentricity"] for m in measurements if m.get("nucleus_eccentricity") is not None]

    if nuc_major:
        sc2 = axes[1].scatter(nuc_minor, nuc_major, c=nuc_ecc,
                              cmap="RdYlBu_r", alpha=0.7, edgecolors="black", s=40)
        plt.colorbar(sc2, ax=axes[1], label="Eccentricity")
        lim2 = max(max(nuc_major), max(nuc_minor)) * 1.1
        axes[1].plot([0, lim2], [0, lim2], "k--", alpha=0.3)
    axes[1].set_xlabel("Малая ось (px)")
    axes[1].set_ylabel("Большая ось (px)")
    axes[1].set_title("Ядра")
    axes[1].set_aspect("equal")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cell_nucleus_comparison(
    measurements: list,
    save_path: str = None,
    title: str = "Сравнение размеров клетки и ядра",
):
    """Scatter: размер клетки vs размер ядра + NCR распределение."""
    valid = [m for m in measurements if m.get("nucleus_area") is not None]
    if not valid:
        return

    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    # 1. Cell area vs Nucleus area
    ca = [m["cell_area"] for m in valid]
    na = [m["nucleus_area"] for m in valid]
    ncr = [m["ncr"] for m in valid]

    sc = axes[0].scatter(ca, na, c=ncr, cmap="plasma", alpha=0.7,
                         edgecolors="black", s=40)
    plt.colorbar(sc, ax=axes[0], label="NCR")
    axes[0].set_xlabel("Площадь клетки (px²)")
    axes[0].set_ylabel("Площадь ядра (px²)")
    axes[0].set_title("Площадь: клетка vs ядро")

    # 2. Cell major vs Nucleus major
    cm = [m["cell_major_axis"] for m in valid]
    nm = [m["nucleus_major_axis"] for m in valid]
    axes[1].scatter(cm, nm, alpha=0.7, edgecolors="black", s=40, color="steelblue")
    axes[1].set_xlabel("Большая ось клетки (px)")
    axes[1].set_ylabel("Большая ось ядра (px)")
    axes[1].set_title("Большая ось: клетка vs ядро")

    # 3. NCR histogram
    axes[2].hist(ncr, bins=25, color="goldenrod", edgecolor="black", alpha=0.7)
    axes[2].axvline(np.mean(ncr), color="red", linestyle="--",
                    label=f"Mean={np.mean(ncr):.3f}")
    axes[2].set_xlabel("Ядерно-цитоплазматическое отношение (NCR)")
    axes[2].set_ylabel("Количество")
    axes[2].set_title("Распределение NCR")
    axes[2].legend()

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [✓] Сравнение клетка/ядро: {save_path}")
    plt.close(fig)
