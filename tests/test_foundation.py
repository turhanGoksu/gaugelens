"""Design B's geometry (D22); the models themselves are not loaded here."""

import math
import subprocess
import sys

import cv2
import numpy as np
import pytest

from gaugelens import foundation as F

CENTRE = (F.SIDE / 2, F.SIDE / 2)


def test_importing_design_b_loads_no_model_library() -> None:
    code = "import sys, gaugelens.foundation; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False"


def test_empty_runs_wrap_around_the_circle() -> None:
    filled = np.ones(360, bool)
    filled[350:] = False
    filled[:20] = False  # one gap of 30 degrees across 0
    filled[100:105] = False
    runs = sorted(F._empty_runs(filled), key=lambda r: -r[1])
    assert runs == [(350, 30), (100, 5)]
    assert F._empty_runs(np.zeros(360, bool)) == []


def test_a_tilted_face_is_straightened_into_a_circle() -> None:
    face = np.zeros((600, 800), np.uint8)
    cv2.ellipse(face, (400, 300), (200, 120), 30, 0, 360, 1, -1)
    m = F._straighten(face.astype(bool))
    flat = cv2.warpAffine(face, m, (F.SIDE, F.SIDE)) > 0
    contours, _ = cv2.findContours(
        flat.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    (cx, cy), (d1, d2), _ = cv2.fitEllipse(max(contours, key=cv2.contourArea))
    assert (cx, cy) == pytest.approx(CENTRE, abs=2)
    assert d1 == pytest.approx(2 * F.RADIUS, rel=0.02)
    assert d2 == pytest.approx(2 * F.RADIUS, rel=0.02)


def bar(angle: float, length: float, width: int) -> np.ndarray:
    mask = np.zeros((F.SIDE, F.SIDE), np.uint8)
    end = F._polar(CENTRE, angle, length * F.RADIUS)
    cv2.line(mask, tuple(map(int, CENTRE)), tuple(map(int, end)), 1, width)
    return mask.astype(bool)


def test_the_needle_is_the_long_thin_mask_through_the_centre() -> None:
    needle = bar(60.0, 0.8, 6)
    blob = np.zeros_like(needle)
    cv2.circle(blob.view(np.uint8), tuple(map(int, CENTRE)), 60, 1, -1)
    off_centre = bar(200.0, 0.9, 6)
    off_centre = np.roll(off_centre, 150, axis=1)  # long and thin, but elsewhere
    mask, tip = F._needle([blob, off_centre, needle], CENTRE)
    assert mask is needle
    assert F._angle(CENTRE, tip) == pytest.approx(60.0, abs=1.0)
    assert math.dist(tip, CENTRE) / F.RADIUS == pytest.approx(0.8, abs=0.03)


def test_scale_ends_border_the_widest_empty_arc() -> None:
    # A light face with ticks every 9 degrees from 225 clockwise to 135.
    flat = np.full((F.SIDE, F.SIDE, 3), 235, np.uint8)
    for k in range(31):
        angle = (225 + 9 * k) % 360
        a = F._polar(CENTRE, angle, 0.75 * F.RADIUS)
        b = F._polar(CENTRE, angle, 0.92 * F.RADIUS)
        cv2.line(flat, tuple(map(int, a)), tuple(map(int, b)), (20, 20, 20), 3)
    face = np.zeros((F.SIDE, F.SIDE), bool)
    cv2.circle(face.view(np.uint8), tuple(map(int, CENTRE)), int(F.RADIUS), 1, -1)
    needle = np.zeros_like(face)
    min_angle, max_angle, sure = F._scale_ends(flat, face, needle, CENTRE)
    assert sure
    assert min_angle == pytest.approx(225.0, abs=2.0)
    assert max_angle == pytest.approx(135.0, abs=2.0)
