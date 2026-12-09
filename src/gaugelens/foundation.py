"""Design B: read a gauge with foundation models, without any training.

1. Grounding DINO finds the dial from the text "a pressure gauge".
2. SAM 2.1, prompted with that box, outlines the face. An ellipse fitted to
   it is stretched into a circle, which undoes most of the camera tilt.
3. SAM 2.1, prompted at the centre of the straightened face, outlines the
   needle; its point farthest from the centre is the tip.
4. The scale ends border the widest empty arc of the tick ring, the dead
   zone, once the needle is masked out.

The models come from Hugging Face ``transformers`` (both Apache-2.0) and are
loaded on first use; ``import gaugelens.foundation`` loads neither them nor
PyTorch. The thresholds below were set before running on any dev image and
were not tuned on the dev sets: Design B measures what works with no
training and no fitting (D22).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from gaugelens.geometry import DEFAULT_EDGE_MARGIN, GaugeScale
from gaugelens.status import Status

DETECTOR = "IDEA-Research/grounding-dino-tiny"
SEGMENTER = "facebook/sam2.1-hiera-small"
# The model revisions D22 was measured with, so a later upload changes nothing.
DETECTOR_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
SEGMENTER_REVISION = "ee5bba1d82bb8749febdf90f45e84b687142ba03"
PROMPT = "a pressure gauge."
MIN_DIAL_SCORE = 0.3
SIDE = 512  # the straightened face is drawn on a SIDE x SIDE canvas
RADIUS = 0.45 * SIDE
RING_SEARCH = (40, 100)  # where to look for the tick ring, in % of the radius
MIN_NEEDLE_REACH = 0.45  # the tip must reach this share of the radius
MAX_NEEDLE_AREA = 0.12  # a needle covers at most this share of the face
MAX_NEEDLE_THINNESS = 0.25  # width over length, roughly; see _needle
AMBIGUOUS_GAP = 0.7  # a second gap this close to the widest makes ends unsure
MIN_FACE_SHARE = 0.3  # the face fills at least this share of the dial box
MIN_ROUNDNESS = 0.85  # mask area over the area of its fitted ellipse
# Needle prompts: rings of points around the centre, so one lands on the
# needle whatever its direction; a point on the hub alone outlines the hub.
NEEDLE_RINGS = (0.2, 0.35)  # shares of the face radius
NEEDLE_DIRECTIONS = 36
NEEDLE_THROUGH_CENTRE = 0.12  # the needle passes this close to the centre


@dataclass(frozen=True)
class FoundationReading:
    status: Status
    value: float | None
    notes: tuple[str, ...] = ()
    box: tuple[float, float, float, float] | None = None
    points: dict[str, tuple[float, float]] = field(default_factory=dict)
    """center, tip, min and max in image pixels, when found."""


class FoundationReader:
    """Holds the two models; build it once and reuse it for many images."""

    def __init__(self, device: str = "cpu"):
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            Sam2Model,
            Sam2Processor,
        )

        self.torch = torch
        self.device = device
        detector = {"revision": DETECTOR_REVISION}
        segmenter = {"revision": SEGMENTER_REVISION}
        self.detector_processor = AutoProcessor.from_pretrained(DETECTOR, **detector)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            DETECTOR, **detector
        )
        self.detector.to(device).eval()
        self.segmenter_processor = Sam2Processor.from_pretrained(SEGMENTER, **segmenter)
        self.segmenter = Sam2Model.from_pretrained(SEGMENTER, **segmenter)
        self.segmenter.to(device).eval()

    def _dial(self, image: np.ndarray) -> tuple[list[float], float] | None:
        h, w = image.shape[:2]
        inputs = self.detector_processor(images=image, text=PROMPT, return_tensors="pt")
        with self.torch.no_grad():
            out = self.detector(**inputs.to(self.device))
        found = self.detector_processor.post_process_grounded_object_detection(
            out, inputs["input_ids"], threshold=MIN_DIAL_SCORE, target_sizes=[(h, w)]
        )[0]
        if len(found["scores"]) == 0:
            return None
        best = int(found["scores"].argmax())
        return found["boxes"][best].tolist(), float(found["scores"][best])

    def _masks(self, image: np.ndarray, **prompt) -> list[np.ndarray]:
        """SAM's candidate masks for every prompt, as boolean arrays."""
        inputs = self.segmenter_processor(images=image, return_tensors="pt", **prompt)
        with self.torch.no_grad():
            out = self.segmenter(**inputs.to(self.device), multimask_output=True)
        masks = self.segmenter_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"]
        )[0]
        return [m.numpy().astype(bool) for per_prompt in masks for m in per_prompt]

    def read(
        self, image: np.ndarray, min_value: float, max_value: float
    ) -> FoundationReading:
        """Read an RGB uint8 image of one gauge."""
        if not min_value < max_value:
            raise ValueError(
                f"min_value must be less than max_value, got {min_value}, {max_value}"
            )
        dial = self._dial(image)
        if dial is None:
            return FoundationReading("unreadable", None, ("no dial found",))
        box, _ = dial
        face = _face(self._masks(image, input_boxes=[[box]]), box)
        straight = _straighten(face)
        if straight is None:
            return FoundationReading(
                "unreadable", None, ("face not round",), tuple(box)
            )
        m = straight
        flat = cv2.warpAffine(image, m, (SIDE, SIDE), flags=cv2.INTER_LINEAR)
        flat_face = cv2.warpAffine(face.astype(np.uint8), m, (SIDE, SIDE)) > 0
        centre = (SIDE / 2, SIDE / 2)
        prompts = [
            [list(_polar(centre, 360 * k / NEEDLE_DIRECTIONS, ring * RADIUS))]
            for ring in NEEDLE_RINGS
            for k in range(NEEDLE_DIRECTIONS)
        ]
        needles = self._masks(
            flat, input_points=[prompts], input_labels=[[[1]] * len(prompts)]
        )
        found = _needle(needles, centre)
        if found is None:
            return FoundationReading(
                "unreadable", None, ("needle not found",), tuple(box)
            )
        needle, tip = found
        ends = _scale_ends(flat, flat_face, needle, centre)
        if ends is None:
            return FoundationReading(
                "unreadable", None, ("scale ends not found",), tuple(box)
            )
        min_angle, max_angle, sure = ends
        inverse = cv2.invertAffineTransform(m)
        points = {
            "center": _apply(inverse, centre),
            "tip": _apply(inverse, tip),
            "min": _apply(inverse, _polar(centre, min_angle, 0.85 * RADIUS)),
            "max": _apply(inverse, _polar(centre, max_angle, 0.85 * RADIUS)),
        }
        scale = GaugeScale(min_value, max_value, min_angle, max_angle)
        reading = scale.read_angle(_angle(centre, tip), DEFAULT_EDGE_MARGIN)
        if reading.position != "in_range":
            return FoundationReading(reading.position, None, (), tuple(box), points)
        status: Status = "ok" if sure else "low_confidence"
        notes = () if sure else ("scale ends ambiguous",)
        return FoundationReading(status, reading.value, notes, tuple(box), points)


def _angle(centre, point) -> float:
    """Clock angle: 0 at 12 o'clock, clockwise, y down."""
    return (
        math.degrees(math.atan2(point[0] - centre[0], -(point[1] - centre[1]))) % 360.0
    )


def _polar(centre, angle: float, radius: float) -> tuple[float, float]:
    a = math.radians(angle)
    return (centre[0] + radius * math.sin(a), centre[1] - radius * math.cos(a))


def _apply(m: np.ndarray, p) -> tuple[float, float]:
    return (
        float(m[0, 0] * p[0] + m[0, 1] * p[1] + m[0, 2]),
        float(m[1, 0] * p[0] + m[1, 1] * p[1] + m[1, 2]),
    )


def _roundness(mask: np.ndarray) -> float:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return 0.0
    _, (d1, d2), _ = cv2.fitEllipse(contour)
    return float(mask.sum() / max(1.0, math.pi * d1 * d2 / 4))


def _face(masks: list[np.ndarray], box: list[float]) -> np.ndarray:
    """The dial face: the smallest round mask that still fills much of the
    box. The largest is often the whole gauge, bezel included, and its rim
    would sit where the ticks are expected."""
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    faces = [
        m
        for m in masks
        if m.sum() >= MIN_FACE_SHARE * box_area and _roundness(m) >= MIN_ROUNDNESS
    ]
    return (
        min(faces, key=lambda m: m.sum())
        if faces
        else max(masks, key=lambda m: m.sum())
    )


def _straighten(face: np.ndarray) -> np.ndarray | None:
    """Affine map that turns the face's ellipse into a circle of RADIUS at
    the canvas centre, keeping its orientation."""
    contours, _ = cv2.findContours(
        face.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return None
    (cx, cy), (d1, d2), angle = cv2.fitEllipse(contour)
    if min(d1, d2) < 0.5 * max(d1, d2) or min(d1, d2) < 20:
        return None
    t = math.radians(angle)
    rotate = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    stretch = np.diag([2 * RADIUS / d1, 2 * RADIUS / d2])
    linear = rotate @ stretch @ rotate.T
    offset = np.array([SIDE / 2, SIDE / 2]) - linear @ np.array([cx, cy])
    return np.hstack([linear, offset[:, None]])


def _farthest(mask: np.ndarray, centre) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    d = (xs - centre[0]) ** 2 + (ys - centre[1]) ** 2
    i = int(np.argmax(d))
    return float(xs[i]), float(ys[i])


def _needle(
    masks: list[np.ndarray], centre
) -> tuple[np.ndarray, tuple[float, float]] | None:
    """The needle and its tip: a long, thin candidate that passes by the
    centre. Thin means the spread across its long axis is under
    MAX_NEEDLE_THINNESS of the spread along it; a bar of width w and length
    l has a ratio of w/l. The tip is the needle's far end along that axis,
    which a stray blob at its side cannot move."""
    face_area = math.pi * RADIUS**2
    cx, cy = int(round(centre[0])), int(round(centre[1]))
    near = int(NEEDLE_THROUGH_CENTRE * RADIUS)
    best, best_reach = None, 0.0
    for mask in masks:
        area = mask.sum()
        if area < 20 or area > MAX_NEEDLE_AREA * face_area:
            continue
        if not mask[cy - near : cy + near + 1, cx - near : cx + near + 1].any():
            continue
        ys, xs = np.nonzero(mask)
        pts = np.stack([xs, ys], 1).astype(np.float64)
        values, vectors = np.linalg.eigh(np.cov(pts.T))
        if math.sqrt(max(values[0], 0.0) / max(values[1], 1e-9)) > MAX_NEEDLE_THINNESS:
            continue
        axis = vectors[:, 1]
        along = (pts - np.array(centre)) @ axis
        i = int(np.argmax(np.abs(along)))
        reach = abs(along[i]) / RADIUS
        if MIN_NEEDLE_REACH <= reach <= 1.1 and reach > best_reach:
            tip = (
                float(centre[0] + along[i] * axis[0]),
                float(centre[1] + along[i] * axis[1]),
            )
            best, best_reach = (mask, tip), reach
    return best


def _scale_ends(
    flat: np.ndarray, face: np.ndarray, needle: np.ndarray, centre
) -> tuple[float, float, bool] | None:
    """(min angle, max angle, sure) from the widest empty arc of the ticks.

    The tick ring sits at a different radius on every dial, so it is found
    first: the radius at which the print alternates most often with the
    face around the circle. A solid rim alternates rarely, numbers sometimes,
    ticks at every few degrees.
    """
    gray = cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ys, xs = np.mgrid[0:SIDE, 0:SIDE]
    r = np.hypot(xs - centre[0], ys - centre[1]) / RADIUS
    hidden = cv2.dilate(needle.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    usable = face & ~hidden & (r <= 1.0)
    if usable.sum() < 1000:
        return None
    level = np.median(gray[usable])
    spread = np.median(np.abs(gray[usable] - level)) + 1.0
    # Print is the minority far from the face's tone, on light or dark faces.
    dark, light = gray < level - 3 * spread, gray > level + 3 * spread
    ink = dark if (dark & usable).sum() >= (light & usable).sum() else light
    angles = (
        (np.degrees(np.arctan2(xs - centre[0], -(ys - centre[1]))) % 360) // 1
    ).astype(int)
    rings = np.clip((r * 100).astype(int), 0, 100)  # 1% steps of the radius
    alternations = np.zeros(101)
    for ring in range(RING_SEARCH[0], RING_SEARCH[1] + 1):
        sel = usable & (rings == ring)
        if sel.sum() < 360:
            continue
        hit = np.bincount(angles[sel & ink], minlength=360) > 0
        seen = np.bincount(angles[sel], minlength=360) > 0
        alternations[ring] = np.sum(hit[seen] != np.roll(hit, 1)[seen])
    best = int(np.argmax(alternations))
    if alternations[best] == 0:
        return None
    # The rows around the best one that still alternate at least half as often.
    lo = hi = best
    while lo - 1 >= RING_SEARCH[0] and alternations[lo - 1] >= 0.5 * alternations[best]:
        lo -= 1
    while hi + 1 <= RING_SEARCH[1] and alternations[hi + 1] >= 0.5 * alternations[best]:
        hi += 1
    band = usable & (rings >= lo) & (rings <= hi)
    hits = np.bincount(angles[band & ink], minlength=360)
    covered = np.bincount(angles[band], minlength=360)
    filled = (hits > 0) | (covered == 0)  # an arc hidden by the needle is not a gap
    gaps = _empty_runs(filled)
    if not gaps:
        return None
    gaps.sort(key=lambda g: -g[1])
    start, length = gaps[0]
    if not 30 <= length <= 200:
        return None
    sure = len(gaps) == 1 or gaps[1][1] < AMBIGUOUS_GAP * length
    # The gap runs clockwise from the max mark to the min mark: the max mark
    # is the filled bin just before it, the min mark the one just after.
    max_angle = (start - 0.5) % 360
    min_angle = (start + length + 0.5) % 360
    return float(min_angle), float(max_angle), sure


def _empty_runs(filled: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each circular run of empty one-degree bins."""
    n = len(filled)
    if filled.all() or not filled.any():
        return []
    first = int(np.argmax(filled))  # begin at a filled bin, so runs do not wrap
    runs, start = [], None
    for k in range(1, n + 1):
        i = (first + k) % n
        if not filled[i] and start is None:
            start = i
        elif filled[i] and start is not None:
            runs.append((start, (i - start) % n))
            start = None
    return runs


def _as_dict(reading: FoundationReading) -> dict[str, Any]:
    return {
        "status": reading.status,
        "value": reading.value,
        "notes": list(reading.notes),
        "box": list(reading.box) if reading.box else None,
        "points": {k: list(v) for k, v in reading.points.items()},
    }
