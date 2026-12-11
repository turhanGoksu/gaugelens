import math
import re
from pathlib import Path

import numpy as np
import pytest

import gaugelens
from gaugelens import reader
from gaugelens.reader import (
    DETECTOR_FILE,
    POINTS_FILE,
    DialReader,
    check_inputs,
    judge,
    load_image,
)


def at(angle: float) -> list[float]:
    t = math.radians(angle)
    return [200 + 100 * math.sin(t), 200 - 100 * math.cos(t)]


POINTS = {"center": [200, 200], "tip": at(0), "min": at(225), "max": at(135)}
SURE = {"center": 0.9, "tip": 0.9, "min": 0.9, "max": 0.9}


# --- judge ---------------------------------------------------------------------


def test_judge_reads_the_needle_between_the_marks() -> None:
    assert judge(POINTS, SURE, 0.0, 10.0) == ("ok", pytest.approx(5.0), [])
    assert judge(POINTS | {"tip": at(200)}, SURE, 0, 10)[0] == "below_range"
    assert judge(POINTS | {"tip": at(160)}, SURE, 0, 10)[0] == "above_range"


def test_judge_flags_a_weak_point_only_on_an_in_range_reading() -> None:
    weak = SURE | {"min": 0.4}
    status, value, notes = judge(POINTS, weak, 0.0, 10.0)
    assert (status, value) == ("low_confidence", pytest.approx(5.0))
    assert notes == ["uncertain min (heatmap peak 0.40)"]
    assert judge(POINTS | {"tip": at(200)}, weak, 0, 10)[0] == "below_range"
    assert judge(POINTS, SURE | {"min": 0.54}, 0, 10)[0] == "ok"


def test_judge_with_the_mark_angles_uses_only_the_pivot_and_the_tip() -> None:
    lost = POINTS | {"min": None, "max": None}
    weak = SURE | {"min": 0.1, "max": 0.1}
    status, value, _ = judge(lost, weak, 0.0, 10.0, min_angle=225, max_angle=135)
    assert (status, value) == ("ok", pytest.approx(5.0))
    # The given angles win over the marks the model found.
    status, value, _ = judge(POINTS, SURE, 0.0, 10.0, min_angle=270, max_angle=90)
    assert (status, value) == ("ok", pytest.approx(5.0))
    status, value, _ = judge(POINTS, SURE, 0.0, 10.0, min_angle=0, max_angle=180)
    assert (status, value) == ("ok", pytest.approx(0.0))
    weak_tip = SURE | {"tip": 0.3}
    assert judge(lost, weak_tip, 0, 10, 225, 135)[0] == "low_confidence"


def test_judge_turns_points_it_cannot_use_into_unreadable() -> None:
    assert judge(POINTS | {"tip": None}, SURE, 0, 10) == (
        "unreadable",
        None,
        ["not found: tip"],
    )
    status, value, notes = judge(POINTS | {"tip": [200, 200]}, SURE, 0, 10)
    assert (status, value) == ("unreadable", None) and "center" in notes[0]
    assert judge(POINTS | {"max": at(225)}, SURE, 0, 10)[0] == "unreadable"


# --- inputs ----------------------------------------------------------------------


def test_a_missing_range_or_unit_is_the_callers_error() -> None:
    with pytest.raises(ValueError, match="min=0, max=10"):
        check_inputs(None, 10, "bar")
    with pytest.raises(ValueError, match="min=0, max=10"):
        check_inputs(0, None, "bar")
    with pytest.raises(ValueError, match="unit=''"):
        check_inputs(0, 10, None)
    assert check_inputs(0, 10, "") == (0.0, 10.0, "", None, None)
    assert check_inputs(np.float32(-1), np.int64(6), "bar")[:2] == (-1.0, 6.0)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((10, 0, "bar"), ValueError),
        ((5, 5, "bar"), ValueError),
        ((0, math.inf, "bar"), ValueError),
        ((math.nan, 10, "bar"), ValueError),
        (("0", 10, "bar"), TypeError),
        ((False, 10, "bar"), TypeError),
        ((0, 10, 3), TypeError),
        ((0, 10, "bar", 225, None), ValueError),
        ((0, 10, "bar", None, 135), ValueError),
        ((0, 10, "bar", 90, 90), ValueError),
        ((0, 10, "bar", 90, math.nan), ValueError),
    ],
)
def test_a_wrong_input_raises(args, error) -> None:
    with pytest.raises(error):
        check_inputs(*args)


def test_images_load_as_rgb_uint8(tmp_path: Path) -> None:
    rgb = np.zeros((4, 6, 3), np.uint8)
    rgb[..., 0] = 255  # red
    assert np.array_equal(load_image(rgb), rgb)
    rgba = np.dstack([rgb, np.full((4, 6), 7, np.uint8)])
    assert np.array_equal(load_image(rgba), rgb)
    assert load_image(np.full((4, 6), 9, np.uint8)).shape == (4, 6, 3)
    with pytest.raises(ValueError, match="uint8"):
        load_image(rgb.astype(np.float32))
    with pytest.raises(ValueError, match="empty"):
        load_image(np.zeros((0, 6, 3), np.uint8))
    with pytest.raises(TypeError):
        load_image([[0]])
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "none.jpg")
    (tmp_path / "text.jpg").write_text("not an image")
    with pytest.raises(ValueError, match="decode"):
        load_image(tmp_path / "text.jpg")


def test_photos_are_turned_upright_and_kept_in_rgb(tmp_path: Path) -> None:
    image_module = pytest.importorskip("PIL.Image")
    red = np.zeros((100, 200, 3), np.uint8)
    red[..., 0] = 255
    exif = image_module.Exif()
    exif[0x0112] = 6  # the camera was turned: rotate 90 degrees to show it
    path = tmp_path / "turned é.jpg"
    image_module.fromarray(red).save(path, exif=exif.tobytes(), quality=95)
    for image in (path, str(path), image_module.open(path)):
        loaded = load_image(image)
        assert loaded.shape == (200, 100, 3)
        assert loaded[..., 0].min() > 200 and loaded[..., 2].max() < 50


# --- the reader, on stand-in models ------------------------------------------


class Detector:
    """One dial in the middle of the image, or none."""

    def __init__(self, found: bool = True) -> None:
        self.found = found

    def run(self, _, feeds):
        assert feeds["pixel_values"].shape == (1, 3, 640, 640)
        scores = np.zeros((1, 3, 5), np.float32)
        scores[0, 0, 0] = 0.9 if self.found else 0.1
        boxes = np.full((1, 3, 4), 0.5, np.float32)
        return [scores, boxes]


class HeatmapNet:
    """Gaussian peaks: the tip straight up, the marks at 225 and 135 degrees."""

    PEAKS = {"center": (32, 32), "tip": (32, 12), "min": (18, 46), "max": (46, 46)}

    def __init__(self, height: float = 0.9) -> None:
        self.height = height

    def run(self, _, feeds):
        assert feeds["image"].shape == (1, 3, 256, 256)
        ys, xs = np.mgrid[0:64, 0:64]
        maps = [
            self.height * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / 8.0)
            for x, y in self.PEAKS.values()
        ]
        return [np.stack(maps)[None].astype(np.float32)]


@pytest.fixture
def models(tmp_path: Path, monkeypatch) -> Path:
    for name in (DETECTOR_FILE, POINTS_FILE):
        (tmp_path / name).write_bytes(name.encode())
        monkeypatch.setitem(
            reader.MODEL_SHA256, name, reader.sha256_file(tmp_path / name)
        )
    nets = {DETECTOR_FILE: Detector(), POINTS_FILE: HeatmapNet()}
    monkeypatch.setattr(reader, "session", lambda path, threads: nets[Path(path).name])
    return tmp_path


def test_the_reader_reads_the_best_dial(models: Path) -> None:
    image = np.zeros((200, 300, 3), np.uint8)
    r = DialReader(models).read(image, min=0, max=10, unit="bar")
    assert (r.status, r.value, r.unit, r.notes) == ("ok", pytest.approx(5.0), "bar", ())
    assert r.box == pytest.approx((75, 50, 225, 150)) and r.score == pytest.approx(0.9)
    assert r.points["center"] == pytest.approx((150, 100), abs=1e-6)
    assert r.peaks["tip"] == pytest.approx(0.9)
    r = DialReader(models).read(image, 0, 10, "bar", min_angle=0, max_angle=180)
    assert r.value == pytest.approx(0.0)


def test_a_photo_without_a_dial_has_no_gauge(models: Path) -> None:
    dial_reader = DialReader(models)
    dial_reader.detector = Detector(found=False)
    r = dial_reader.read(np.zeros((50, 50, 3), np.uint8), 0, 10, "bar")
    assert (r.status, r.value, r.notes, r.box) == (
        "no_gauge",
        None,
        ("no dial found",),
        None,
    )


def test_weak_heatmaps_make_the_reading_low_confidence(models: Path) -> None:
    dial_reader = DialReader(models)
    dial_reader.heatmap_net = HeatmapNet(height=0.3)
    r = dial_reader.read(np.zeros((200, 300, 3), np.uint8), 0, 10, "")
    assert (r.status, r.value) == ("low_confidence", pytest.approx(5.0))


def test_only_the_measured_models_load(models: Path) -> None:
    (models / POINTS_FILE).write_bytes(b"another model")
    with pytest.raises(ValueError, match="SHA-256"):
        DialReader(models)
    (models / POINTS_FILE).unlink()
    with pytest.raises(FileNotFoundError, match=POINTS_FILE):
        DialReader(models)


def test_read_checks_the_range_before_it_looks_for_models(monkeypatch) -> None:
    monkeypatch.delenv(reader.MODEL_DIR_ENV, raising=False)
    monkeypatch.setattr(reader, "downloaded_models", lambda: pytest.fail("download"))
    with pytest.raises(ValueError, match="min=0, max=10"):
        gaugelens.read(np.zeros((9, 9, 3), np.uint8))


def test_without_a_folder_the_pinned_models_are_downloaded(
    tmp_path: Path, monkeypatch
) -> None:
    import huggingface_hub

    calls = []

    def download(repo, name, revision):
        calls.append((repo, name, revision))
        return str(tmp_path / "snapshot" / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.delenv(reader.MODEL_DIR_ENV, raising=False)
    reader.downloaded_models.cache_clear()
    assert reader.model_dir() == tmp_path / "snapshot"
    assert reader.model_dir() == tmp_path / "snapshot"  # once per process
    reader.downloaded_models.cache_clear()
    assert calls == [
        (reader.MODEL_REPO, DETECTOR_FILE, reader.MODEL_REVISION),
        (reader.MODEL_REPO, POINTS_FILE, reader.MODEL_REVISION),
    ]
    assert re.fullmatch("[0-9a-f]{40}", reader.MODEL_REVISION)  # a commit, not a branch
    monkeypatch.setenv(reader.MODEL_DIR_ENV, str(tmp_path))
    assert reader.model_dir() == tmp_path
    assert reader.model_dir(tmp_path / "mine") == tmp_path / "mine"


def test_read_finds_the_models_through_the_environment(
    models: Path, monkeypatch
) -> None:
    reader._reader.cache_clear()
    monkeypatch.setenv(reader.MODEL_DIR_ENV, str(models))
    r = gaugelens.read(np.zeros((200, 300, 3), np.uint8), min=0, max=10, unit="bar")
    assert (r.status, r.value) == ("ok", pytest.approx(5.0))
    reader._reader.cache_clear()
