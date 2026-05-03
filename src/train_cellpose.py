"""
Обучение ML-модели для сегментации эритроцитов рыб.

Поддерживает:
- Cellpose: fine-tuning предобученной модели cyto2
- StarDist: обучение с нуля или fine-tuning

Использование:
    python -m src.train_cellpose --data data/annotations --epochs 100
"""

import os
import argparse
import numpy as np
import glob


def train_cellpose(
    data_dir: str,
    model_name: str = "cyto2",
    n_epochs: int = 100,
    learning_rate: float = 0.1,
    batch_size: int = 8,
    channels: list = None,
    save_dir: str = "models",
    use_gpu: bool = True,
):
    """
    Fine-tune Cellpose модель на размеченных данных эритроцитов рыб.

    Args:
        data_dir: папка с изображениями и масками (*_masks.png)
        model_name: базовая модель ('cyto2', 'cyto', 'nuclei')
        n_epochs: количество эпох
        learning_rate: скорость обучения
        batch_size: размер батча
        channels: каналы [cytoplasm, nucleus], по умолчанию [0, 0] (grayscale)
        save_dir: папка для сохранения модели
    """
    try:
        from cellpose import models, io
        from cellpose import train as cp_train
    except ImportError:
        print("=" * 60)
        print("Cellpose не установлен. Установите:")
        print("  pip install cellpose>=3.0")
        print("  pip install torch  # для GPU")
        print("=" * 60)
        return

    if channels is None:
        channels = [0, 0]  # grayscale

    os.makedirs(save_dir, exist_ok=True)

    # Загрузка данных
    image_files = sorted(glob.glob(os.path.join(data_dir, "*.png")))
    image_files = [f for f in image_files if "_masks" not in f and "_overlay" not in f]

    print(f"Найдено {len(image_files)} изображений для обучения")

    images = []
    masks = []
    for img_path in image_files:
        basename = os.path.splitext(img_path)[0]
        mask_path = f"{basename}_masks.png"

        if not os.path.exists(mask_path):
            print(f"  [!] Маска не найдена: {mask_path}, пропуск")
            continue

        import cv2
        from .utils import load_image as _load_img

        img = _load_img(img_path)
        mask = _load_img(mask_path, cv2.IMREAD_UNCHANGED)

        if img is not None and mask is not None:
            images.append(img)
            masks.append(mask)
            print(f"  [+] {os.path.basename(img_path)}: {mask.max()} объектов")

    if not images:
        print("[!] Нет данных для обучения!")
        return

    # Инициализация модели
    model = models.CellposeModel(
        gpu=use_gpu,
        model_type=model_name,
    )

    # Fine-tuning
    print(f"\nЗапуск fine-tuning: {model_name}")
    print(f"  Эпох: {n_epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Каналы: {channels}")

    model_path = model.train(
        images,
        masks,
        channels=channels,
        n_epochs=n_epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        save_path=save_dir,
        model_name="cellpose_fish_rbc",
    )

    print(f"\n[✓] Модель сохранена: {model_path}")
    return model_path


def train_stardist(
    data_dir: str,
    n_epochs: int = 100,
    patch_size: tuple = (256, 256),
    n_rays: int = 32,
    save_dir: str = "models",
    use_gpu: bool = True,
):
    """
    Обучение StarDist модели.

    Args:
        data_dir: папка с подпапками images/ и masks/
        n_epochs: количество эпох
        patch_size: размер патча для обучения
        n_rays: количество лучей StarDist
        save_dir: папка для сохранения
    """
    try:
        from stardist import StarDist2D
        from stardist.models import Config2D
        from csbdeep.utils import normalize
    except ImportError:
        print("=" * 60)
        print("StarDist не установлен. Установите:")
        print("  pip install stardist tensorflow")
        print("=" * 60)
        return

    import cv2

    # Загрузка данных
    images_dir = os.path.join(data_dir, "images")
    masks_dir = os.path.join(data_dir, "masks")

    image_files = sorted(glob.glob(os.path.join(images_dir, "*.png")))
    print(f"Найдено {len(image_files)} изображений")

    X, Y = [], []
    for img_path in image_files:
        basename = os.path.basename(img_path)
        mask_path = os.path.join(masks_dir, basename)

        if not os.path.exists(mask_path):
            continue

        from .utils import load_image as _load_img
        img = _load_img(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = _load_img(mask_path, cv2.IMREAD_UNCHANGED)

        X.append(normalize(img, 1, 99.8))
        Y.append(mask)

    if not X:
        print("[!] Нет данных!")
        return

    # Разделение train/val
    n_val = max(1, len(X) // 5)
    X_train, X_val = X[:-n_val], X[-n_val:]
    Y_train, Y_val = Y[:-n_val], Y[-n_val:]

    # Конфигурация
    config = Config2D(
        n_rays=n_rays,
        grid=(2, 2),
        n_channel_in=3,
        train_patch_size=patch_size,
        train_epochs=n_epochs,
        train_batch_size=4,
    )

    model = StarDist2D(config, name="stardist_fish_rbc", basedir=save_dir)
    model.train(X_train, Y_train, validation_data=(X_val, Y_val))

    print(f"\n[✓] Модель сохранена: {save_dir}/stardist_fish_rbc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение ML модели")
    parser.add_argument("--data", type=str, required=True, help="Папка с данными")
    parser.add_argument("--model", type=str, default="cellpose",
                        choices=["cellpose", "stardist"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--no-gpu", action="store_true")

    args = parser.parse_args()

    if args.model == "cellpose":
        train_cellpose(args.data, n_epochs=args.epochs,
                       learning_rate=args.lr, use_gpu=not args.no_gpu)
    else:
        train_stardist(args.data, n_epochs=args.epochs,
                       use_gpu=not args.no_gpu)
