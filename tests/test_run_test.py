"""The one-time test runner and its scoring (protocol, D24), on made-up data."""

import csv
import hashlib

import numpy as np
import pytest

from evaluation import run_test

FIELDS = [
    "id",
    "sha256",
    "eligible",
    "min",
    "max",
    "unit",
    "inferred_end",
    "uneven_scale",
    "status",
    "value",
    "sure",
    "notes",
]


def write_labels(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" for key in FIELDS} | row)
    return path


def label(image_id, status="value", value="5", **extra):
    return {
        "id": image_id,
        "eligible": "yes",
        "min": "0",
        "max": "10",
        "unit": "bar",
        "status": status,
        "value": value if status == "value" else "",
        "sure": "yes",
    } | extra


def test_pages_skip_the_removed_candidate(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(run_test, "REMOVED_PAGE", 3)
    rows = [label(f"i{n}") for n in range(1, 6)]
    rows[2]["notes"] = "same gauge: 4/5"  # row 3 had page 4
    rows[3]["notes"] = "same gauge 4/5"
    read = run_test.read_rows(write_labels(tmp_path / "labels.csv", rows))
    assert [r["page"] for r in read] == [1, 2, 4, 5, 6]
    groups = run_test.gauge_groups(read)
    assert groups["i3"] == groups["i4"] != groups["i5"]
    assert len(set(groups.values())) == 4


def test_a_note_that_misses_its_own_page_is_refused(tmp_path) -> None:
    rows = [label("i1", notes="same gauge: 2/3"), label("i2"), label("i3")]
    read = run_test.read_rows(write_labels(tmp_path / "labels.csv", rows))
    with pytest.raises(ValueError, match="i1"):
        run_test.gauge_groups(read)


def test_wilson_interval() -> None:
    low, high = run_test.wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)


def test_gauge_bootstrap_resamples_whole_gauges() -> None:
    assert run_test.gauge_bootstrap(np.ones(6), list("aabbcc")) == (1.0, 1.0)
    # One gauge with many photos decides much more when photos are resampled
    # one by one than when gauges are: the gauge interval is wider.
    hits = np.array([1.0] * 10 + [0.0] * 5)
    groups = ["big"] * 10 + list("vwxyz")
    low, high = run_test.gauge_bootstrap(hits, groups)
    wilson_low, wilson_high = run_test.wilson(10, 15)
    assert high - low > wilson_high - wilson_low
    assert run_test.gauge_bootstrap(hits, groups) == (low, high)  # fixed seed


def test_inputs_hold_no_reading_and_need_the_labeled_file(tmp_path) -> None:
    image = tmp_path / "i1.jpg"
    image.write_bytes(b"photo")
    digest = hashlib.sha256(b"photo").hexdigest()
    labels = write_labels(tmp_path / "labels.csv", [label("i1", sha256=digest)])
    (inputs,) = run_test.load_inputs(tmp_path, labels)
    assert inputs == {
        "image": "i1",
        "path": str(image),
        "min_value": 0.0,
        "max_value": 10.0,
        "unit": "bar",
    }
    image.write_bytes(b"another photo")
    with pytest.raises(SystemExit, match="not the file that was labeled"):
        run_test.load_inputs(tmp_path, labels)


def test_fetch_keeps_only_the_labeled_files(tmp_path) -> None:
    digest = hashlib.sha256(b"photo").hexdigest()
    labels = write_labels(tmp_path / "labels.csv", [label("i1", sha256=digest)])
    sources = tmp_path / "sources.csv"
    sources.write_text("id,downloaded_url\ni1,https://upload.example/a/B.JPG?x=1\n")
    assert run_test.fetch(tmp_path / "img", labels, sources, lambda url: b"photo") == 1
    assert (tmp_path / "img" / "i1.jpg").read_bytes() == b"photo"
    with pytest.raises(SystemExit, match="no longer the file"):
        run_test.fetch(tmp_path / "other", labels, sources, lambda url: b"changed")


def test_run_waits_for_the_freeze_and_runs_once(monkeypatch, tmp_path) -> None:
    protocol = tmp_path / "protocol.md"
    protocol.write_text("# Protocol\n\n_Status: draft._\n")
    monkeypatch.setattr(run_test, "_commit", lambda: "abc")
    with pytest.raises(SystemExit, match="not frozen"):
        run_test.run("a0", tmp_path, tmp_path / "out", protocol=protocol)
    protocol.write_text("# Protocol\n\n_Status: frozen on 2026-12-10._\n")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "a0.jsonl").write_text("")
    with pytest.raises(SystemExit, match="runs on the test set once"):
        run_test.run("a0", tmp_path, tmp_path / "out", protocol=protocol)


def prediction(image_id, status="ok", value=5.0):
    return {"image": image_id, "status": status, "value": value, "seconds": 0.1}


def test_scores_and_gate(tmp_path) -> None:
    rows = [label(f"v{n}") for n in range(10)] + [
        label("low", status="below_range"),
        label("blur", status="unreadable"),
    ]
    rows[0]["uneven_scale"] = "yes"
    truth = run_test.load_truth(write_labels(tmp_path / "labels.csv", rows))
    a = [prediction(f"v{n}") for n in range(6)] + [
        prediction("v6", value=6.0),  # 10% FS off with ok: confidently wrong
        prediction("v7", value=6.0),
        prediction("v8", "low_confidence", 6.0),  # flagged wrong
        prediction("v9", "unreadable", None),
        prediction("low", "below_range", None),
        prediction("blur", "ok", 3.0),
    ]
    a0 = [prediction(f"v{n}", "unreadable", None) for n in range(10)] + [
        prediction("low", "ok", 0.0),
        prediction("blur", "unreadable", None),
    ]
    scores = run_test.score_design(truth, a)
    every = scores["all"]
    assert every["accuracy_2%"]["share"] == pytest.approx(0.6)
    assert every["coverage"]["share"] == pytest.approx(0.9)
    assert every["confidently_wrong"]["share"] == pytest.approx(0.2)
    assert every["flagged_wrong"]["share"] == pytest.approx(0.1)
    assert every["abstained"]["share"] == pytest.approx(0.1)
    assert scores["without uneven_scale"]["accuracy_2%"]["images"] == 9
    assert scores["off_scale"]["handled"]["share"] == 1.0
    assert scores["unreadable_images"]["given_ok"]["share"] == 1.0
    assert run_test.score_design(truth, a0)["off_scale"]["given_ok"]["share"] == 1.0

    verdict = run_test.gate(truth, a, a0)
    better, useful, honest = verdict["conditions"].values()
    assert better["pass"]
    assert useful["pass"]  # 60% meets "at least 60%"
    assert not honest["pass"]  # 20% confidently wrong
    assert not verdict["pass"]


def test_design_a_must_use_the_measured_models(monkeypatch, tmp_path) -> None:
    (tmp_path / "way1").mkdir()
    (tmp_path / "way1" / "model.onnx").write_bytes(b"other")
    monkeypatch.setattr(run_test, "A_MODELS", {"way1/model.onnx": "0" * 64})
    with pytest.raises(SystemExit, match="not the model that was measured"):
        run_test._check_a_models(tmp_path)
