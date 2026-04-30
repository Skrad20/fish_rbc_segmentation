"""Визуализация результатов сегментации и измерений."""

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from .utils import colormap_labels, overlay_contours


def plot_segmentation_result(
    image: np.ndarray,
    labels: np.ndarray,
    measurements: list,
    save_path: str = None,
    title: str = "",
    show_ids: bool = True,
    show_ellipses: bool = True,
):
    """
    Визуализация результатов сегментации: оригинал, маска, overlay.
    """
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 1. Оригинал
    axes[0].imshow(rgb)
    axes[0].set_title("Оригинал")
    axes[0].axis("off")

    # 2. Маска (раскрашенная)
    colored = colormap_labels(labels)
    axes[1].imshow(colored)
    axes[1].set_title(f"Instance Segmentation ({labels.max()} клеток)")
    axes[1].axis("off")

    # 3. Overlay с контурами и эллипсами
    overlay = overlay_contours(image, labels, color=(0, 255, 0), thickness=2)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    axes[2].imshow(overlay_rgb)

    if show_ellipses and measurements:
        for m in measurements:
            if m.get("ellipse") is not None:
                el = m["ellipse"]
                ellipse_patch = Ellipse(
                    xy=(el[0][0], el[0][1]),
                    width=el[1][0],
                    height=el[1][1],
                    angle=el[2],
                    fill=False,
                    edgecolor="red",
                    linewidth=1.5,
                    linestyle="--",
                )
                axes[2].add_patch(ellipse_patch)

            if show_ids:
                axes[2].text(
                    m["centroid_x"], m["centroid_y"],
                    str(m["label_id"]),
                    color="yellow", fontsize=6,
                    ha="center", va="center",
                    fontweight="bold",
                )

    axes[2].set_title("Overlay + Эллипсы")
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
    """Гистограммы распределения размеров."""
    import pandas as pd

    if not measurements:
        return

    df = pd.DataFrame(measurements)

    params = [
        ("major_axis", "Большая ось (px)", "steelblue"),
        ("minor_axis", "Малая ось (px)", "coral"),
        ("area", "Площадь (px²)", "seagreen"),
        ("eccentricity", "Эксцентриситет", "orchid"),
        ("aspect_ratio", "Aspect Ratio", "goldenrod"),
        ("solidity", "Solidity", "slategray"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, (col, label, color) in enumerate(params):
        if col in df.columns:
            values = df[col].dropna()
            axes[i].hist(values, bins=25, color=color, edgecolor="black", alpha=0.7)
            axes[i].axvline(values.mean(), color="red", linestyle="--",
                           label=f"Mean={values.mean():.1f}")
            axes[i].axvline(values.median(), color="black", linestyle=":",
                           label=f"Median={values.median():.1f}")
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
    """Визуализация промежуточных этапов (debug mode)."""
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
    """Scatter plot большой vs малой оси."""
    if not measurements:
        return

    major = [m["major_axis"] for m in measurements]
    minor = [m["minor_axis"] for m in measurements]
    ecc = [m["eccentricity"] for m in measurements]

    fig, ax = plt.subplots(figsize=(8, 8))
    sc = ax.scatter(minor, major, c=ecc, cmap="RdYlBu_r", alpha=0.7, edgecolors="black", s=40)
    plt.colorbar(sc, ax=ax, label="Eccentricity")

    # Линия 1:1
    lim = max(max(major), max(minor)) * 1.1
    ax.plot([0, lim], [0, lim], "k--", alpha=0.3, label="1:1")

    ax.set_xlabel("Малая ось (px)")
    ax.set_ylabel("Большая ось (px)")
    ax.set_title(title)
    ax.legend()
    ax.set_aspect("equal")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
