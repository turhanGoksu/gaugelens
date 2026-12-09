"""Run a design on a labeled dev set and print the scores.

    python -m evaluation.run_dev data/synthetic/dev --method a0 --workers 8
    python -m evaluation.run_dev measurebench --method a0 --workers 8
    python -m evaluation.run_dev aalborg --method a0
    python -m evaluation.run_dev aalborg-static --method a0 --workers 8
    python -m evaluation.run_dev measurebench --method way1 --models models/design_a

``way1`` ... ``way3`` are the ONNX files of D17's three ways, read on CPU by
``training/readers.py`` from ``--models`` (default ``models/design_a``).
``b`` is Design B (``gaugelens.foundation``); it needs the ``foundation`` extra.
``c`` and ``c_auto`` are Design C with Qwen (``GAUGELENS_QWEN``, on a GPU),
with and without the range in the question; ``gemini`` and ``gemini_auto``
ask Gemini's free tier (``GAUGELENS_GEMINI``, ``GEMINI_API_KEY``), as a
reference, with public dev photos only (D23). Gemini's answers are kept in
runs/gemini-answers.jsonl, so a stopped run resumes.

A folder is a synthetic set with ``labels.jsonl``; a name is one of the real
dev sets in ``evaluation/real_dev.py``. Predictions go to
runs/<dataset>-<method>.jsonl so failures can be inspected. Dev sets only:
the test set has its own one-time runner. ``--saved`` scores the predictions
file of an earlier run again, such as one made on Kaggle.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from evaluation.aalborg import read_frames
from evaluation.metrics import ANSWERED, Outcome, score, summarize
from evaluation.real_dev import LOADERS, Label
from gaugelens import __version__
from gaugelens.classical import read_classical

# Labels per job. Frames of one video share a job so the video is decoded once.
FILES_PER_JOB = 8
FRAMES_PER_JOB = 64


def _images(batch: list[Label]) -> list[np.ndarray]:
    if "video" not in batch[0]:
        return [np.asarray(Image.open(b["path"]).convert("RGB")) for b in batch]
    frames = read_frames(Path(batch[0]["video"]), (b["frame"] for b in batch))
    return [cv2.cvtColor(frames[b["frame"]], cv2.COLOR_BGR2RGB) for b in batch]


def _read_a0(batch: list[Label]) -> list[dict[str, Any]]:
    predictions = []
    for label, image in zip(batch, _images(batch), strict=True):
        start = time.perf_counter()
        reading = read_classical(image, label["min_value"], label["max_value"])
        predictions.append(
            {
                "image": label["image"],
                "status": reading.status,
                "value": reading.value,
                "notes": list(reading.notes),
                "seconds": time.perf_counter() - start,
            }
        )
    return predictions


def _read_design_a(way: str, batch: list[Label]) -> list[dict[str, Any]]:
    from training import readers

    models = Path(os.environ.get("GAUGELENS_MODELS", "models/design_a"))
    predictions = []
    for label, image in zip(batch, _images(batch), strict=True):
        start = time.perf_counter()
        reading = readers.read(
            way, image, label["min_value"], label["max_value"], models
        )
        predictions.append(
            {"image": label["image"], "seconds": time.perf_counter() - start} | reading
        )
    return predictions


_foundation = None


def _read_b(batch: list[Label]) -> list[dict[str, Any]]:
    """Design B (D22): Grounding DINO and SAM 2.1, loaded once per process."""
    global _foundation
    if _foundation is None:
        import torch

        from gaugelens.foundation import FoundationReader

        torch.set_num_threads(2)
        _foundation = FoundationReader()
    from gaugelens.foundation import _as_dict

    predictions = []
    for label, image in zip(batch, _images(batch), strict=True):
        start = time.perf_counter()
        reading = _foundation.read(image, label["min_value"], label["max_value"])
        predictions.append(
            {"image": label["image"], "seconds": time.perf_counter() - start}
            | _as_dict(reading)
        )
    return predictions


_vlms: dict[str, Any] = {}


def _vlm(kind: str):
    """One model per process. Qwen runs on the GPU; Gemini is a web API."""
    if kind not in _vlms:
        from gaugelens import vlm

        if kind == "qwen":
            _vlms[kind] = vlm.QwenVLM(
                os.environ.get("GAUGELENS_QWEN", vlm.QWEN_MODEL),
                os.environ.get("GAUGELENS_QWEN_DTYPE", "float16"),
            )
        else:
            _vlms[kind] = SavedAnswers(
                vlm.GeminiVLM(os.environ.get("GAUGELENS_GEMINI", vlm.GEMINI_MODEL))
            )
    return _vlms[kind]


class SavedAnswers:
    """Writes each web API answer to a file the moment it arrives.

    A Gemini run takes hours and can stop on a daily limit or a dropped
    connection; run again, it asks only what it has no answer to yet. The
    answer is kept with the model, image and question it belongs to.
    """

    def __init__(self, vlm: Any, path: Path = Path("runs") / "gemini-answers.jsonl"):
        self.vlm = vlm
        self.path = path
        self.image = ""
        self.last: dict[str, Any] = {}
        self.answers: dict[tuple[str, str, str], dict[str, Any]] = {}
        if path.exists():
            for row in map(json.loads, path.open()):
                self.answers[row["model"], row["image"], row["question"]] = row

    def ask(self, image: np.ndarray, text: str) -> str:
        key = (self.vlm.model, self.image, text)
        if key not in self.answers:
            start = time.perf_counter()
            answer = self.vlm.ask(image, text)
            row = dict(zip(("model", "image", "question"), key, strict=True)) | {
                "answer": answer,
                "version": self.vlm.last_version,
                "seconds": time.perf_counter() - start,
            }
            self.path.parent.mkdir(exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            self.answers[key] = row
        self.last = self.answers[key]
        return self.last["answer"]


def _read_c(kind: str, known_range: bool, batch: list[Label]) -> list[dict[str, Any]]:
    """Design C (D23): a VLM asked for the reading, with or without the range."""
    from gaugelens.vlm import read_with

    model = _vlm(kind)
    predictions = []
    for label, image in zip(batch, _images(batch), strict=True):
        start = time.perf_counter()
        if isinstance(model, SavedAnswers):
            model.image = label["image"]
        reading = read_with(
            model,
            image,
            label["min_value"],
            label["max_value"],
            label.get("unit", ""),
            known_range,
        )
        seconds = time.perf_counter() - start
        if isinstance(model, SavedAnswers):
            seconds, version = model.last["seconds"], model.last["version"]
        else:
            version = model.model.name_or_path
        predictions.append(
            {
                "image": label["image"],
                "seconds": seconds,
                "status": reading.status,
                "value": reading.value,
                "notes": list(reading.notes),
                "answer": reading.answer,
                "model": version,
            }
        )
    return predictions


METHODS = {
    "a0": _read_a0,
    "b": _read_b,
    "c": partial(_read_c, "qwen", True),
    "c_auto": partial(_read_c, "qwen", False),
    "gemini": partial(_read_c, "gemini", True),
    "gemini_auto": partial(_read_c, "gemini", False),
    "way1": partial(_read_design_a, "way1"),
    "way2": partial(_read_design_a, "way2"),
    "way3": partial(_read_design_a, "way3"),
}


def batches(labels: list[Label]) -> list[list[Label]]:
    """Consecutive labels of one source, so a video is read in one pass."""
    jobs: list[list[Label]] = []
    for label in labels:
        video = label.get("video")
        size = FRAMES_PER_JOB if video else FILES_PER_JOB
        if jobs and len(jobs[-1]) < size and jobs[-1][0].get("video") == video:
            jobs[-1].append(label)
        else:
            jobs.append([label])
    return jobs


def _tilt_bucket(label: dict[str, Any]) -> str:
    tilt = max(abs(label["capture"]["tilt_x"]), abs(label["capture"]["tilt_y"]))
    for edge in (10, 20, 30):
        if tilt < edge:
            return f"tilt <{edge}"
    return "tilt >=30"


def load_synthetic(folder: Path) -> list[Label]:
    lines = (folder / "labels.jsonl").read_text().splitlines()
    return [
        label
        | {
            "path": str(folder / label["image"]),
            "group": label["image"],
            "buckets": [_tilt_bucket(label)],
        }
        for label in map(json.loads, lines)
    ]


def stability(
    labels: list[Label], outcomes: list[Outcome], predictions: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Per gauge whose needle does not move: how alike its frames were read.

    Spreads are in fractions of full scale, over the frames read as a number.
    """
    report: dict[str, dict[str, Any]] = {}
    for gauge in dict.fromkeys(label["group"] for label in labels):
        rows = [
            (lab, o, p)
            for lab, o, p in zip(labels, outcomes, predictions, strict=True)
            if lab["group"] == gauge
        ]
        lab = rows[0][0]
        span = lab["max_value"] - lab["min_value"]
        values = np.array([p["value"] for _, _, p in rows if p["value"] is not None])
        right = [
            o.status in ANSWERED if o.expected == "in_range" else o.status == o.expected
            for _, o, _ in rows
        ]
        report[gauge] = {
            "frames": len(rows),
            "expected": rows[0][1].expected,
            "statuses": dict(Counter(o.status for _, o, _ in rows)),
            "status_right": sum(right) / len(rows),
            "within_2%": sum(
                o.error is not None and o.error <= 0.02 for _, o, _ in rows
            )
            / len(rows),
            "numbers": len(values),
            "spread_p5_p95": float(np.subtract(*np.percentile(values, [95, 5]))) / span
            if len(values)
            else None,
            "spread_max_min": float(values.max() - values.min()) / span
            if len(values)
            else None,
        }
    return report


def _pct(v: float | None) -> str:
    return "   -  " if v is None else f"{v:6.1%}"


def _print_summary(title: str, summary: dict[str, Any]) -> None:
    print(
        f"{title:16s} n={summary['in_range_images']:4d}"
        f"  within 1/2/5% FS: {_pct(summary['within_1%'])} {_pct(summary['within_2%'])}"
        f" {_pct(summary['within_5%'])}"
        f"  confidently wrong (>2%): {_pct(summary['confidently_wrong_2%'])}"
        f"  abstained: {_pct(summary['abstained'])}"
        f"  said off-scale: {_pct(summary['false_out_of_range'])}"
        f"  median err: {_pct(summary['median_error'])}"
        + (
            f"  | off-scale n={summary['out_of_range_images']}"
            f" status right {_pct(summary['out_of_range_correct'])}"
            if "out_of_range_images" in summary
            else ""
        )
    )


def _print_stability(report: dict[str, dict[str, Any]]) -> None:
    print("stability, needle does not move (spreads over the frames read as a number):")
    print(
        "gauge  frames  expected     status right  within 2%  numbers"
        "  spread p5-p95  max-min  statuses"
    )
    for gauge, r in report.items():
        print(
            f"{gauge:6s} {r['frames']:6d}  {r['expected']:11s}"
            f"  {_pct(r['status_right'])}       {_pct(r['within_2%'])}"
            f"  {r['numbers']:7d}"
            f"  {_pct(r['spread_p5_p95'])}         {_pct(r['spread_max_min'])}"
            f"   {r['statuses']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help=f"a folder, or one of: {', '.join(LOADERS)}")
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--models", default=None, help="folder of the ONNX files")
    parser.add_argument(
        "--saved",
        action="store_true",
        help="score runs/<dataset>-<method>.jsonl from an earlier run, such as "
        "one on Kaggle, instead of reading the images again",
    )
    args = parser.parse_args()
    if args.models:
        os.environ["GAUGELENS_MODELS"] = args.models  # inherited by the workers

    if args.dataset in LOADERS:
        name, labels = args.dataset, LOADERS[args.dataset]()
    else:
        folder = Path(args.dataset)
        name, labels = folder.name, load_synthetic(folder)
    labels = labels[: args.limit]
    out = Path("runs") / f"{name}-{args.method}.jsonl"
    if args.saved:
        predictions = [json.loads(line) for line in out.open()]
        if [p["image"] for p in predictions] != [label["image"] for label in labels]:
            raise SystemExit(f"{out} does not hold the images of {name}, in order")
    elif args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = batches(labels)
            reader = METHODS[args.method]
            predictions = [p for done in pool.map(reader, jobs) for p in done]
    else:
        reader = METHODS[args.method]
        predictions = [p for job in batches(labels) for p in reader(job)]

    outcomes = [
        score(lab, p["status"], p["value"])
        for lab, p in zip(labels, predictions, strict=True)
    ]
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        for prediction, outcome in zip(predictions, outcomes, strict=True):
            record = prediction | {"expected": outcome.expected, "error": outcome.error}
            f.write(json.dumps(record) + "\n")

    summary = summarize(outcomes)
    seconds = sorted(p["seconds"] for p in predictions)
    gauges = len({label["group"] for label in labels})
    print(f"{args.method} on {name} | gaugelens {__version__} | {platform.platform()}")
    print(f"images: {len(labels)} of {gauges} gauges | statuses: {summary['statuses']}")
    print(
        f"out-of-range needles: {summary.get('out_of_range_images', 0)}, "
        f"status right {summary.get('out_of_range_correct', 0):.1%}, "
        f"given as ok {summary.get('out_of_range_given_ok', 0):.1%}"
    )
    median_ms = seconds[len(seconds) // 2] * 1000
    print(f"latency per image (CPU, one process): median {median_ms:.0f} ms")
    _print_summary("all", summary)
    buckets: dict[str, list[Outcome]] = {}
    for label, outcome in zip(labels, outcomes, strict=True):
        for bucket in label["buckets"]:
            buckets.setdefault(bucket, []).append(outcome)
    for bucket in sorted(buckets):
        _print_summary(bucket, summarize(buckets[bucket]))
    if any("video" in label for label in labels):
        _print_stability(stability(labels, outcomes, predictions))
    print(f"predictions: {out}")


if __name__ == "__main__":
    main()
