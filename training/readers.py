"""Read gauges with the ONNX files of D17's three ways, on CPU.

    <models>/way1/model.onnx   D-FINE: dials and points as boxes
    <models>/way2/model.onnx   heatmaps on a dial crop; the box comes from way 1
    <models>/way3/model.onnx   Keypoint R-CNN

ONNX Runtime, numpy and OpenCV only. Ways 1 and 2 run through the library's
own functions (``gaugelens.reader``), so what is measured here is what the
library does.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from gaugelens import reader
from gaugelens.decode import POINTS
from gaugelens.reader import judge
from training import preprocess

WAYS = ("way1", "way2", "way3")


@cache
def session(path: str) -> ort.InferenceSession:
    return reader.session(path, threads=1)  # the dev runner parallelises over images


def _file(models: Path, way: str) -> str:
    path = models / way / "model.onnx"
    if not path.exists():
        raise SystemExit(f"Missing {path}: download it from the Kaggle run (D17).")
    return str(path)


def kprcnn_dial(image: np.ndarray, models: Path) -> dict[str, Any] | None:
    x, scale = preprocess.kprcnn_input(image)
    boxes, _, scores, keypoints, _ = session(_file(models, "way3")).run(
        None, {"image": x}
    )
    if len(scores) == 0:
        return None
    i = int(np.argmax(scores))
    return {
        "score": float(scores[i]),
        "box": [float(v) * scale for v in boxes[i]],
        "points": {
            key: [float(keypoints[i][j][0]) * scale, float(keypoints[i][j][1]) * scale]
            for j, key in enumerate(POINTS)
        },
    }


def find(way: str, image: np.ndarray, models: Path) -> dict[str, Any] | None:
    """The best dial and its points, or None when no dial is found."""
    if way == "way3":
        return kprcnn_dial(image, models)
    dials = reader.find_dials(session(_file(models, "way1")), image)
    if not dials:
        return None
    dial = dials[0]
    if way == "way2":
        net = session(_file(models, "way2"))
        points, peaks = reader.find_points(net, image, dial["box"])
        dial = dial | {"points": points, "peaks": peaks}
    return dial


def read(
    way: str, image: np.ndarray, min_value: float, max_value: float, models: Path
) -> dict[str, Any]:
    """Status and value as D17 defines them, plus what was found."""
    dial = find(way, image, models)
    if dial is None:
        return {"status": "unreadable", "value": None, "notes": ["no dial found"]}
    found = {"box": dial["box"], "points": dial["points"], "score": dial["score"]}
    if "peaks" in dial:
        found["peaks"] = dial["peaks"]
    status, value, notes = judge(
        dial["points"], dial.get("peaks", {}), min_value, max_value
    )
    return {"status": status, "value": value, "notes": notes} | found
