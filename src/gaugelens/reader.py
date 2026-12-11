"""Read a dial gauge with Design A (D18, D20), the design that read the
test set best (D25).

Two ONNX models run on the CPU with ONNX Runtime:

    dial_detector.onnx    D-FINE finds the dial
    point_heatmaps.onnx   a heatmap net finds the needle pivot, the needle
                          tip and the min and max marks on a crop of the dial

The four points give the reading through ``gaugelens.points``. The trainers
and the evaluation runners call the same functions, so the library reads a
photo exactly as the models were measured.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from gaugelens import preprocess
from gaugelens.decode import POINTS, detector_dials, heatmap_peaks
from gaugelens.geometry import GaugeScale, point_to_angle
from gaugelens.points import GaugePoints, read_points
from gaugelens.status import Status

if TYPE_CHECKING:
    import onnxruntime as ort

# A reading is low_confidence when a point it uses has a heatmap peak below
# this. Chosen on MeasureBench by a rule fixed beforehand: catch the most
# readings more than 2% FS off while flagging at most 10% of the right ones
# (D20).
LOW_PEAK = 0.54

DETECTOR_FILE = "dial_detector.onnx"
POINTS_FILE = "point_heatmaps.onnx"
# The files measured on the dev sets (D18-D21) and the test set (D25).
MODEL_SHA256 = {
    DETECTOR_FILE: "ab70fc0e5162478b64c583c86e6f59a988d6f1e5822cb9209a8ca6b4acb8a7b3",
    POINTS_FILE: "b0b918cd0228e589be736953ebe79640ea768d08eb233c0cfe33ffe9336c8436",
}
MODEL_DIR_ENV = "GAUGELENS_MODEL_DIR"
# Where the files are downloaded from (docs/model-card.md). The revision pins
# one upload: a later upload changes nothing until a release pins it.
MODEL_REPO = "Turhan123/gaugelens-dial-reader"
MODEL_REVISION = "450171401d390ab379b87f4d94f3356fc0d37150"

ImageInput = Any  # a path, an RGB numpy array or a PIL image; see load_image


@dataclass(frozen=True)
class Reading:
    """One gauge read from one photo.

    ``value`` is set only when ``status`` is ``ok`` or ``low_confidence``.
    """

    status: Status
    value: float | None
    unit: str
    notes: tuple[str, ...] = ()
    """Why the status is not ``ok``, in plain words."""
    box: tuple[float, float, float, float] | None = None
    """The dial in image pixels: x0, y0, x1, y1."""
    score: float | None = None
    """How sure the detector is that the box holds a dial, from 0 to 1."""
    points: dict[str, tuple[float, float]] = field(default_factory=dict)
    """``center`` (the needle pivot), ``tip``, ``min`` and ``max`` (the end
    marks of the scale) in image pixels, y pointing down."""
    peaks: dict[str, float] = field(default_factory=dict)
    """Each point's heatmap peak: how sure the point model is, 1 at best."""


# --- the two models ----------------------------------------------------------


def session(path: str | Path, threads: int | None = None) -> ort.InferenceSession:
    """An ONNX Runtime session on the CPU; ``threads=None`` lets it choose."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def find_dials(
    detector: ort.InferenceSession, image: np.ndarray
) -> list[dict[str, Any]]:
    """Dials the detector finds in an RGB image, best first: ``box``,
    ``score`` and the detector's own guess of the points."""
    h, w = image.shape[:2]
    scores, boxes = detector.run(
        None, {"pixel_values": preprocess.detector_input(image)[None]}
    )
    return detector_dials(scores[0], boxes[0], w, h)


def find_points(
    heatmap_net: ort.InferenceSession, image: np.ndarray, box: Sequence[float]
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """The four points in image pixels, and each heatmap's peak value: how
    sure the model is of that point (a training target peaks at 1)."""
    m = preprocess.crop_matrix(list(box))
    x = preprocess.crop_input(preprocess.crop(image, m))[None]
    (heatmaps,) = heatmap_net.run(None, {"image": x})
    peaks = {
        key: peak
        for key, (_, _, peak) in zip(POINTS, heatmap_peaks(heatmaps[0]), strict=True)
    }
    return preprocess.points_from_heatmaps(heatmaps[0], m), peaks


def judge(
    points: Mapping[str, Sequence[float] | None],
    peaks: Mapping[str, float],
    min_value: float,
    max_value: float,
    min_angle: float | None = None,
    max_angle: float | None = None,
) -> tuple[Status, float | None, list[str]]:
    """Status, value and notes from the points (D17, D20).

    With the mark angles given, only the pivot and the tip are used. An
    in-range reading is ``low_confidence`` when a point it uses has a
    heatmap peak below ``LOW_PEAK``.
    """
    scale = None
    if min_angle is not None and max_angle is not None:
        # Outside the try: a bad scale is the caller's error, not the image's.
        scale = GaugeScale(min_value, max_value, min_angle, max_angle)
    used = POINTS if scale is None else ("center", "tip")
    missing = [key for key in used if points.get(key) is None]
    if missing:
        return "unreadable", None, [f"not found: {', '.join(missing)}"]
    p = {key: tuple(points[key]) for key in used}
    try:
        if scale is None:
            reading = read_points(
                GaugePoints(p["center"], p["tip"], p["min"], p["max"]),
                min_value,
                max_value,
            )
        else:
            reading = scale.read_angle(point_to_angle(p["center"], p["tip"]))
    except ValueError as error:
        return "unreadable", None, [str(error)]
    status: Status = "ok" if reading.position == "in_range" else reading.position
    weakest = min(
        ((key, peak) for key, peak in peaks.items() if key in used),
        key=lambda kv: kv[1],
        default=None,
    )
    if status == "ok" and weakest is not None and weakest[1] < LOW_PEAK:
        notes = [f"uncertain {weakest[0]} (heatmap peak {weakest[1]:.2f})"]
        return "low_confidence", reading.value, notes
    return status, reading.value, []


# --- inputs ------------------------------------------------------------------


def load_image(image: ImageInput) -> np.ndarray:
    """An RGB uint8 array from a file path, a numpy array or a PIL image.

    A numpy array must be RGB (not OpenCV's BGR), gray or RGBA, uint8. A file
    or a PIL image is turned upright as its camera's EXIF tag says.
    """
    if isinstance(image, str | os.PathLike):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"no image file at {path}")
        # imdecode, unlike imread, opens any path on Windows; both apply EXIF.
        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"{path} is not an image OpenCV can decode")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if type(image).__module__.startswith("PIL."):
        from PIL import ImageOps

        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    if not isinstance(image, np.ndarray):
        raise TypeError(
            "image must be a file path, a numpy array or a PIL image, "
            f"got {type(image).__name__}"
        )
    if image.dtype != np.uint8:
        raise ValueError(f"an image array must be uint8, got {image.dtype}")
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        rgb = np.ascontiguousarray(image[:, :, :3])
    else:
        raise ValueError(
            f"an image array must be (H, W), (H, W, 3) or (H, W, 4), got {image.shape}"
        )
    if rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError(f"the image is empty: {image.shape}")
    return rgb


def _number(name: str, x: object) -> float:
    if not isinstance(x, numbers.Real) or isinstance(x, bool):
        raise TypeError(f"{name} must be a number, got {type(x).__name__}")
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return float(x)


def check_inputs(
    min_value: object,
    max_value: object,
    unit: object,
    min_angle: object = None,
    max_angle: object = None,
) -> tuple[float, float, str, float | None, float | None]:
    """The caller's scale, checked: a missing or wrong input is the caller's
    error and raises, while what the photo shows becomes a status (D1)."""
    if min_value is None or max_value is None:
        raise ValueError(
            "gaugelens reads a gauge whose range you know: pass min and max "
            "as printed on the dial, e.g. read(photo, min=0, max=10, unit='bar')"
        )
    if unit is None:
        raise ValueError("pass unit as printed on the dial, or unit='' for none")
    if not isinstance(unit, str):
        raise TypeError(f"unit must be a string, got {type(unit).__name__}")
    low, high = _number("min", min_value), _number("max", max_value)
    if low >= high:
        raise ValueError(f"min must be less than max, got {low} >= {high}")
    if (min_angle is None) != (max_angle is None):
        raise ValueError("pass both min_angle and max_angle, or neither")
    if min_angle is None:
        return low, high, unit, None, None
    angles = _number("min_angle", min_angle), _number("max_angle", max_angle)
    GaugeScale(low, high, *angles)  # raises when both marks share one angle
    return low, high, unit, *angles


# --- the reader --------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@cache
def downloaded_models() -> Path:
    """The pinned model files from Hugging Face, downloaded on first use.
    Later calls, and later processes, read them from Hugging Face's cache
    without going online."""
    from huggingface_hub import hf_hub_download

    paths = [
        Path(hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION))
        for name in MODEL_SHA256
    ]
    return paths[0].parent  # both files sit in the revision's snapshot folder


def model_dir(models: str | os.PathLike[str] | None = None) -> Path:
    """The folder that holds the two model files: ``models`` if given, else
    ``$GAUGELENS_MODEL_DIR``, else the pinned files from Hugging Face."""
    if models is None:
        models = os.environ.get(MODEL_DIR_ENV)
    if models is None:
        return downloaded_models()
    return Path(models)


class DialReader:
    """Design A's two models, loaded once. Reuse one reader for many photos.

    ``models`` is a folder holding ``dial_detector.onnx`` and
    ``point_heatmaps.onnx``; each file must be the one that was measured.
    Without it, the folder named by ``$GAUGELENS_MODEL_DIR`` is used, or else
    the files are downloaded once from Hugging Face.
    ``threads`` is ONNX Runtime's thread count per model; ``None`` lets it
    choose, which reads about three times faster than one thread.

    Readings move slightly with the thread count and with the versions of
    ONNX Runtime and OpenCV. With ``threads=1`` and the evaluation's versions,
    they match the measured ones exactly. With OpenCV 5.1 instead of 5.0, 88
    of 97 MeasureBench readings moved by less than 0.2% of full scale and no
    score changed, but a ``low_confidence`` reading can move by several
    percent.
    """

    def __init__(
        self,
        models: str | os.PathLike[str] | None = None,
        *,
        threads: int | None = None,
    ) -> None:
        folder = model_dir(models)
        for name, digest in MODEL_SHA256.items():
            path = folder / name
            if not path.is_file():
                raise FileNotFoundError(f"missing model file {path}")
            if sha256_file(path) != digest:
                raise ValueError(
                    f"{path} is not the model gaugelens was measured with "
                    "(its SHA-256 differs)"
                )
        self.folder = folder
        self.detector = session(folder / DETECTOR_FILE, threads)
        self.heatmap_net = session(folder / POINTS_FILE, threads)

    def read(
        self,
        image: ImageInput,
        min: float | None = None,
        max: float | None = None,
        unit: str | None = None,
        *,
        min_angle: float | None = None,
        max_angle: float | None = None,
    ) -> Reading:
        """Read the most clearly seen dial in the photo; see ``gaugelens.read``."""
        low, high, unit, min_angle, max_angle = check_inputs(
            min, max, unit, min_angle, max_angle
        )
        rgb = load_image(image)
        dials = find_dials(self.detector, rgb)
        if not dials:
            return Reading("no_gauge", None, unit, ("no dial found",))
        dial = dials[0]
        points, peaks = find_points(self.heatmap_net, rgb, dial["box"])
        status, value, notes = judge(points, peaks, low, high, min_angle, max_angle)
        return Reading(
            status,
            value,
            unit,
            tuple(notes),
            box=tuple(dial["box"]),
            score=dial["score"],
            points={key: (xy[0], xy[1]) for key, xy in points.items()},
            peaks=peaks,
        )


@cache
def _reader(folder: Path) -> DialReader:
    return DialReader(folder)


def read(
    image: ImageInput,
    min: float | None = None,
    max: float | None = None,
    unit: str | None = None,
    *,
    min_angle: float | None = None,
    max_angle: float | None = None,
    models: str | os.PathLike[str] | None = None,
) -> Reading:
    """Read one dial gauge in a photo.

    ``min``, ``max`` and ``unit`` are the scale printed on the dial; they
    are required (D1). ``min_angle`` and ``max_angle`` are optional: the
    clock angles of the min and max marks as seen from the needle pivot (0
    at 12 o'clock, growing clockwise). Given, they replace the marks the
    model finds.

    The status says what to make of the value: ``ok``, ``low_confidence``,
    ``below_range``, ``above_range``, ``unreadable`` or ``no_gauge``. A
    photo with several dials is read at its most clearly seen one.

    The first call downloads the two models from Hugging Face (about
    100 MB), unless ``models`` or ``$GAUGELENS_MODEL_DIR`` names a folder
    that holds them. They load once and later calls reuse them.
    """
    check_inputs(min, max, unit, min_angle, max_angle)  # before loading models
    reader = _reader(model_dir(models).resolve())
    return reader.read(image, min, max, unit, min_angle=min_angle, max_angle=max_angle)
