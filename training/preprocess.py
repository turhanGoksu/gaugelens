"""Image preparation for the trainers: the library's (``gaugelens.preprocess``),
plus Keypoint R-CNN's for way 3 (D17).

Numpy and OpenCV only: the readers run without PyTorch, and they must
prepare images exactly as the models saw them in training.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from gaugelens.preprocess import (
    CROP,
    DETECTOR_SIZE,
    HEATMAP,
    MARGIN,
    MEAN,
    STD,
    apply,
    crop,
    crop_input,
    crop_matrix,
    detector_input,
    points_from_heatmaps,
)

__all__ = [
    "CROP",
    "DETECTOR_SIZE",
    "HEATMAP",
    "KPRCNN_MAX_SIDE",
    "MARGIN",
    "MEAN",
    "STD",
    "apply",
    "crop",
    "crop_input",
    "crop_matrix",
    "detector_input",
    "kprcnn_input",
    "points_from_heatmaps",
    "shrink",
]

# Way 3: Keypoint R-CNN resizes to this side at most; larger input only costs time.
KPRCNN_MAX_SIDE = 1066


def shrink(
    image: np.ndarray, gauges: list[dict[str, Any]]
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Scale an image down so its longer side is at most KPRCNN_MAX_SIDE."""
    h, w = image.shape[:2]
    s = min(1.0, KPRCNN_MAX_SIDE / max(h, w))
    if s == 1.0:
        return image, gauges
    image = cv2.resize(
        image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA
    )
    gauges = [{k: [v * s for v in values] for k, values in g.items()} for g in gauges]
    return image, gauges


def kprcnn_input(image: np.ndarray) -> tuple[np.ndarray, float]:
    """(3, H, W) float32 in [0, 1], and the factor back to the image's pixels."""
    small, _ = shrink(image, [])
    scale = image.shape[1] / small.shape[1]
    return small.astype(np.float32).transpose(2, 0, 1) / 255.0, scale
