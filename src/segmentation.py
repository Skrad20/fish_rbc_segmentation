"""
Пайплайн сегментации эритроцитов рыб (CV baseline).

Алгоритм адаптирован для снимков с бирюзовым/зелёным фоном:
1. Предобработка: шумоподавление + CLAHE
2. Выделение переднего плана: Otsu на V-канале + градиентная маска
3. Выделение ядер: LAB b-канал (синий) + L-канал (тёмный)
4. Watershed: разделение слипшихся клеток с маркерами от ядер
5. Постобработка: фильтрация по размеру и форме
"""

import numpy as np
import cv2
from scipy import ndimage
from skimage import measure
from skimage.feature import peak_local_max


class FishRBCSegmenter:
    """Instance segmentation эритроцитов рыб на микрофотографиях."""

    def __init__(
        self,
        min_cell_area: int = 800,
        max_cell_area: int = 30000,
        min_nucleus_area: int = 100,
        max_nucleus_area: int = 5000,
        nucleus_l_thresh: int = 140,
        nucleus_b_thresh: int = 100,
        gradient_thresh: int = 25,
        max_eccentricity: float = 0.95,
        morph_close_iters: int = 4,
        debug: bool = False,
    ):
        self.min_cell_area = min_cell_area
        self.max_cell_area = max_cell_area
        self.min_nucleus_area = min_nucleus_area
        self.max_nucleus_area = max_nucleus_area
        self.nucleus_l_thresh = nucleus_l_thresh
        self.nucleus_b_thresh = nucleus_b_thresh
        self.gradient_thresh = gradient_thresh
        self.max_eccentricity = max_eccentricity
        self.morph_close_iters = morph_close_iters
        self.debug = debug
        self._debug_images = {}

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Предобработка: CLAHE + билатеральная фильтрация."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        corrected = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        denoised = cv2.bilateralFilter(corrected, 9, 75, 75)

        if self.debug:
            self._debug_images["preprocessed"] = denoised
        return denoised

    def segment_nuclei(self, image: np.ndarray) -> np.ndarray:
        """
        Выделение ядер: тёмно-синие области.
        LAB b-канал < threshold (синий) AND L-канал < threshold (тёмный).
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

        nuclei_mask = (
            (b_ch < self.nucleus_b_thresh) & (l_ch < self.nucleus_l_thresh)
        ).astype(np.uint8) * 255

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        nuclei_mask = cv2.morphologyEx(nuclei_mask, cv2.MORPH_OPEN, k, iterations=2)
        nuclei_mask = cv2.morphologyEx(nuclei_mask, cv2.MORPH_CLOSE, k, iterations=2)

        labels = measure.label(nuclei_mask)
        props = measure.regionprops(labels)
        filtered = np.zeros_like(nuclei_mask)
        for p in props:
            if self.min_nucleus_area <= p.area <= self.max_nucleus_area:
                filtered[labels == p.label] = 255

        if self.debug:
            self._debug_images["nuclei_mask"] = filtered
        return filtered

    def segment_foreground(self, image: np.ndarray) -> np.ndarray:
        """
        Выделение переднего плана (клетки vs фон).
        Otsu на V-канале + градиентная маска текстуры.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]

        _, fg_otsu = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
        grad_norm = (grad_mag / grad_mag.max() * 255).astype(np.uint8)
        _, grad_mask = cv2.threshold(
            grad_norm, self.gradient_thresh, 255, cv2.THRESH_BINARY
        )

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        grad_closed = cv2.morphologyEx(
            grad_mask, cv2.MORPH_CLOSE, k, iterations=self.morph_close_iters
        )
        grad_filled = ndimage.binary_fill_holes(grad_closed).astype(np.uint8) * 255

        foreground = cv2.bitwise_or(fg_otsu, grad_filled)

        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, k2, iterations=2)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, k2, iterations=3)
        foreground = ndimage.binary_fill_holes(foreground).astype(np.uint8) * 255

        if self.debug:
            self._debug_images["foreground"] = foreground
        return foreground

    def watershed_split(
        self, foreground: np.ndarray, nuclei: np.ndarray, image: np.ndarray
    ) -> np.ndarray:
        """
        Watershed для разделения слипшихся клеток.
        Маркеры: центроиды ядер внутри переднего плана.
        """
        nuc_labels = measure.label(nuclei)
        nuc_props = measure.regionprops(nuc_labels)

        markers = np.zeros(foreground.shape, dtype=np.int32)
        marker_id = 0

        for p in nuc_props:
            cy, cx = int(p.centroid[0]), int(p.centroid[1])
            if 0 <= cy < foreground.shape[0] and 0 <= cx < foreground.shape[1]:
                if foreground[cy, cx] > 0:
                    marker_id += 1
                    markers[cy, cx] = marker_id

        # Fallback: distance transform максимумы
        if marker_id < 5:
            dist = ndimage.distance_transform_edt(foreground)
            local_max = peak_local_max(dist, min_distance=25, labels=foreground)
            markers = np.zeros(foreground.shape, dtype=np.int32)
            for i, (y, x) in enumerate(local_max, start=1):
                markers[y, x] = i
            marker_id = len(local_max)

        markers_dilated = cv2.dilate(
            markers.astype(np.uint8), np.ones((3, 3), np.uint8)
        ).astype(np.int32)
        markers_final = measure.label(markers_dilated)

        bg_marker = markers_final.max() + 1
        sure_bg = cv2.dilate(foreground, np.ones((5, 5), np.uint8), iterations=3)
        markers_final[sure_bg == 0] = bg_marker

        markers_ws = np.ascontiguousarray(markers_final, dtype=np.int32)
        ws_input = np.ascontiguousarray(image, dtype=np.uint8)
        cv2.watershed(ws_input, markers_ws)

        labels = markers_ws.copy()
        labels[labels == bg_marker] = 0
        labels[labels == -1] = 0
        labels[labels < 0] = 0
        labels = measure.label(labels > 0)

        if self.debug:
            self._debug_images["watershed_labels"] = labels
        return labels

    def postprocess(self, labels: np.ndarray) -> np.ndarray:
        """Фильтрация по размеру и форме, заполнение дыр."""
        props = measure.regionprops(labels)
        filtered = np.zeros_like(labels)
        new_id = 0

        for p in props:
            if (
                self.min_cell_area <= p.area <= self.max_cell_area
                and p.eccentricity < self.max_eccentricity
            ):
                new_id += 1
                mask = labels == p.label
                filled = ndimage.binary_fill_holes(mask)
                filtered[filled] = new_id

        if self.debug:
            self._debug_images["postprocessed"] = filtered
        return filtered

    def segment_nuclei_instances(self, nuclei_binary: np.ndarray) -> np.ndarray:
        """
        Instance segmentation ядер из бинарной маски.
        Каждому ядру присваивается уникальный ID.

        Returns:
            nucleus_labels: int32 маска, 0=фон, 1..M=ядра
        """
        nucleus_labels = measure.label(nuclei_binary)

        # Фильтрация по размеру (аналогично segment_nuclei)
        props = measure.regionprops(nucleus_labels)
        filtered = np.zeros_like(nucleus_labels)
        new_id = 0
        for p in props:
            if self.min_nucleus_area <= p.area <= self.max_nucleus_area:
                new_id += 1
                filtered[nucleus_labels == p.label] = new_id

        if self.debug:
            self._debug_images["nucleus_labels"] = filtered
        return filtered

    def assign_nuclei_to_cells(
        self, cell_labels: np.ndarray, nucleus_labels: np.ndarray
    ) -> dict:
        """
        Соотнести каждое ядро с клеткой, в которой оно находится.

        Логика: для каждого ядра определяем, в какой клетке лежит
        большинство его пикселей (majority vote).

        Returns:
            dict: {cell_id: [nucleus_id, ...], ...}
            Обратный маппинг тоже доступен через nucleus_to_cell.
        """
        cell_to_nuclei = {}
        nucleus_to_cell = {}

        for nuc_id in range(1, nucleus_labels.max() + 1):
            nuc_mask = nucleus_labels == nuc_id
            # Какие cell_id перекрываются с этим ядром
            overlapping_cells = cell_labels[nuc_mask]
            overlapping_cells = overlapping_cells[overlapping_cells > 0]

            if len(overlapping_cells) == 0:
                # Ядро вне клетки — пропускаем
                nucleus_to_cell[nuc_id] = None
                continue

            # Majority vote
            values, counts = np.unique(overlapping_cells, return_counts=True)
            best_cell = values[counts.argmax()]

            nucleus_to_cell[nuc_id] = int(best_cell)
            cell_to_nuclei.setdefault(int(best_cell), []).append(nuc_id)

        self._cell_to_nuclei = cell_to_nuclei
        self._nucleus_to_cell = nucleus_to_cell

        return cell_to_nuclei

    def segment(self, image: np.ndarray) -> tuple:
        """
        Полный пайплайн сегментации.

        Args:
            image: BGR изображение
        Returns:
            (cell_labels, nucleus_labels, cell_to_nuclei):
                cell_labels: int32 маска клеток, 0=фон, 1..N=клетки
                nucleus_labels: int32 маска ядер, 0=фон, 1..M=ядра
                cell_to_nuclei: dict {cell_id: [nucleus_id, ...]}
        """
        self._debug_images = {}

        preprocessed = self.preprocess(image)
        nuclei_binary = self.segment_nuclei(preprocessed)
        foreground = self.segment_foreground(preprocessed)
        cell_labels = self.watershed_split(foreground, nuclei_binary, preprocessed)
        cell_labels = self.postprocess(cell_labels)

        # Instance segmentation ядер
        nucleus_labels = self.segment_nuclei_instances(nuclei_binary)

        # Соотнесение ядер с клетками
        cell_to_nuclei = self.assign_nuclei_to_cells(cell_labels, nucleus_labels)

        return cell_labels, nucleus_labels, cell_to_nuclei

    def get_debug_images(self) -> dict:
        return self._debug_images


def segment_image(image_path: str, debug: bool = False, **kwargs) -> tuple:
    """
    Сегментировать одно изображение.

    Returns:
        (cell_labels, nucleus_labels, cell_to_nuclei, segmenter)
    """
    from .utils import load_image

    image = load_image(image_path)
    segmenter = FishRBCSegmenter(debug=debug, **kwargs)
    cell_labels, nucleus_labels, cell_to_nuclei = segmenter.segment(image)
    return cell_labels, nucleus_labels, cell_to_nuclei, segmenter
