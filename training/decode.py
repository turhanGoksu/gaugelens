"""Moved to ``gaugelens.decode``, which the library reads gauges with; the
trainers keep importing it from here."""

from gaugelens.decode import (
    BOX_MARGIN,
    CLASSES,
    MIN_DIAL_SCORE,
    MIN_POINT_SCORE,
    POINTS,
    detector_dials,
    heatmap_peaks,
)

__all__ = [
    "BOX_MARGIN",
    "CLASSES",
    "MIN_DIAL_SCORE",
    "MIN_POINT_SCORE",
    "POINTS",
    "detector_dials",
    "heatmap_peaks",
]
