"""Run test set v1 once per design and score it by the frozen protocol.

    python -m evaluation.run_test run a0
    python -m evaluation.run_test run a --models models/design_a
    python -m evaluation.run_test run b
    python -m evaluation.run_test fetch data/test_v1          # on Kaggle, for C
    python -m evaluation.run_test run c --images data/test_v1  # on Kaggle
    python -m evaluation.run_test report

``run`` gives a design only the inputs every design gets: the image, ``min``,
``max`` and ``unit`` (D8). It never uses the readings. It refuses to start
before the protocol is frozen, with uncommitted changes, or a second time
for the same design (docs/evaluation-protocol.md). Each start and finish is
logged in runs/test/<design>.log.jsonl, so a technical rerun shows.

``report`` scores every finished run against the labels: the protocol's
metrics on its subsets, with 95% intervals from a bootstrap over gauges and
Wilson intervals over images, and the release gate (D24).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.aalborg import sha256_file
from evaluation.metrics import ABSTAINED, ANSWERED
from gaugelens import __version__

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "evaluation" / "test_set_v1"
LABELS = TEST_DIR / "labels.csv"
SOURCES = TEST_DIR / "sources.csv"
IMAGES = ROOT / "data" / "raw" / "commons"
OUT = ROOT / "runs" / "test"
PROTOCOL = ROOT / "docs" / "evaluation-protocol.md"

# Design name -> the reader in evaluation/run_dev.py.
DESIGNS = {"a0": "a0", "a": "way2", "b": "b", "c": "c", "c_auto": "c_auto"}
NAMES = {
    "a0": "A0, classical",
    "a": "A, the default",
    "b": "B, foundation models",
    "c": "C, Qwen3.5-9B",
    "c_auto": "C without the range",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
# The label pages numbered the 488 first candidates. The one on page 410
# (commons_75537145, a rotated copy) was removed later, so from row 410 of
# labels.csv on, a row's page number is its row number plus one.
REMOVED_PAGE = 410
TOLERANCES = (0.01, 0.02, 0.05)
RESAMPLES = 10_000
SEED = 20261209
GATE_ACCURACY = 0.60  # accuracy at 2% FS, at least (D24)
GATE_CONFIDENTLY_WRONG = 0.10  # confidently wrong at 2% FS, at most (D24)
# Design A's ONNX files as measured in D18-D21; they are not in the repository.
A_MODELS = {
    "way1/model.onnx": "ab70fc0e5162478b64c583c86e6f59a9"
    "88d6f1e5822cb9209a8ca6b4acb8a7b3",
    "way2/model.onnx": "b0b918cd0228e589be736953ebe79640"
    "ea768d08eb233c0cfe33ffe9336c8436",
}


# --- labels and images -------------------------------------------------------


def read_rows(labels: Path = LABELS) -> list[dict[str, Any]]:
    """Every candidate, with the page number it had while it was labeled."""
    with labels.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for number, row in enumerate(rows, 1):
        row["page"] = number if number < REMOVED_PAGE else number + 1
    return rows


def gauge_groups(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Image id -> gauge id. Photos of one gauge share it (D13).

    The labels mark them with ``same gauge: <pages>`` in the notes. Rows with
    a ``gauge`` column (the Aalborg check in the tests) use it directly.
    """
    by_page = {row["page"]: row["id"] for row in rows}
    parent = {row["id"]: row.get("gauge") or row["id"] for row in rows}

    def root(key: str) -> str:
        while parent.get(key, key) != key:
            key = parent[key]
        return key

    for row in rows:
        found = re.search(r"same gauge:?\s*([\d/]+)", row["notes"])
        if not found:
            continue
        pages = [int(p) for p in found.group(1).split("/") if p]
        if row["page"] not in pages:
            raise ValueError(f"{row['id']} (page {row['page']}): its note {pages}")
        for page in pages:
            parent[root(by_page[page])] = root(row["id"])
    return {row["id"]: root(row["id"]) for row in rows}


def _image(folder: Path, image_id: str) -> Path:
    found = [
        p for p in folder.glob(f"{image_id}.*") if p.suffix.lower() in IMAGE_SUFFIXES
    ]
    if len(found) != 1:
        raise SystemExit(
            f"Expected one image {image_id}.* in {folder}, found {len(found)}"
        )
    return found[0]


def load_inputs(images: Path = IMAGES, labels: Path = LABELS) -> list[dict[str, Any]]:
    """What a design gets for each eligible image (D8); no reading.

    Every file must have the SHA-256 that was labeled.
    """
    inputs = []
    for row in read_rows(labels):
        if row["eligible"] != "yes":
            continue
        path = _image(images, row["id"])
        if sha256_file(path) != row["sha256"]:
            raise SystemExit(f"{path} is not the file that was labeled")
        inputs.append(
            {
                "image": row["id"],
                "path": str(path),
                "min_value": float(row["min"]),
                "max_value": float(row["max"]),
                "unit": row["unit"],
            }
        )
    return inputs


def fetch(
    dest: Path,
    labels: Path = LABELS,
    sources: Path = SOURCES,
    get: Callable[[str], bytes] | None = None,
) -> int:
    """Download the eligible images from Commons and check each SHA-256."""
    if get is None:
        from evaluation.commons import _fetch as get
    with sources.open(newline="") as f:
        urls = {row["id"]: row["downloaded_url"] for row in csv.DictReader(f)}
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for row in read_rows(labels):
        if row["eligible"] != "yes":
            continue
        url = urls[row["id"]]
        suffix = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".jpg"
        path = dest / f"{row['id']}{suffix}"
        if not path.exists():
            data = get(url)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise SystemExit(f"{url} is no longer the file that was labeled")
            path.write_bytes(data)
        count += 1
    return count


# --- running -----------------------------------------------------------------


def _require_frozen(protocol: Path = PROTOCOL) -> None:
    if not re.search(r"^_Status: frozen", protocol.read_text(), re.MULTILINE):
        raise SystemExit(f"{protocol} is not frozen; the test set waits for it")


def _commit() -> str:
    """The commit that runs; uncommitted changes to tracked files stop the run."""
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    ).stdout.strip()
    if dirty:
        raise SystemExit("Commit or stash your changes: the test runs committed code")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    ).stdout.strip()


def _check_a_models(models: Path) -> None:
    for name, digest in A_MODELS.items():
        path = models / name
        if not path.exists() or sha256_file(path) != digest:
            raise SystemExit(f"{path} is not the model that was measured on dev")


def _peak_memory_mb() -> dict[str, float]:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 2**20 if sys.platform == "darwin" else peak / 2**10
    memory = {"peak_memory_mb": round(peak_mb)}
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        memory["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    return memory


def _versions() -> dict[str, str]:
    versions = {"gaugelens": __version__, "python": platform.python_version()}
    for name in ("numpy", "cv2", "onnxruntime", "torch", "transformers"):
        module = sys.modules.get(name)
        if module is not None:
            versions[name] = getattr(module, "__version__", "?")
    return versions


def latency(seconds: list[float]) -> dict[str, float | None]:
    """Median and p90 per image, leaving out the first image (warm-up)."""
    after = sorted(seconds[1:])
    if not after:
        return {"median_ms": None, "p90_ms": None}
    p90 = after[min(len(after) - 1, math.ceil(0.9 * len(after)) - 1)]
    return {"median_ms": after[len(after) // 2] * 1000, "p90_ms": p90 * 1000}


def _log(path: Path, entry: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def run(
    design: str,
    images: Path = IMAGES,
    out: Path = OUT,
    labels: Path = LABELS,
    protocol: Path = PROTOCOL,
) -> Path:
    """Read every eligible test image with one design, once."""
    from evaluation import run_dev

    _require_frozen(protocol)
    commit = _commit()
    if design == "a":
        _check_a_models(Path(os.environ.get("GAUGELENS_MODELS", "models/design_a")))
    out.mkdir(parents=True, exist_ok=True)
    predictions_path = out / f"{design}.jsonl"
    if predictions_path.exists():
        raise SystemExit(
            f"{predictions_path} exists: a design runs on the test set once"
        )
    inputs = load_inputs(images, labels)
    log = out / f"{design}.log.jsonl"
    entry = {"design": design, "commit": commit, "platform": platform.platform()}
    _log(log, entry | {"event": "start", "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    reader = run_dev.METHODS[DESIGNS[design]]
    predictions = [p for job in run_dev.batches(inputs) for p in reader(job)]
    with predictions_path.open("w") as f:
        for prediction in predictions:
            f.write(json.dumps(prediction) + "\n")
    _log(
        log,
        entry
        | {"event": "finish", "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        | {"images": len(predictions)}
        | latency([p["seconds"] for p in predictions])
        | _peak_memory_mb()
        | {"versions": _versions()},
    )
    return predictions_path


# --- scoring -----------------------------------------------------------------


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def gauge_bootstrap(
    values: np.ndarray, groups: list[str], resamples: int = RESAMPLES, seed: int = SEED
) -> tuple[float, float]:
    """95% percentile interval of a mean, resampling whole gauges (D13)."""
    keys = {key: i for i, key in enumerate(sorted(set(groups)))}
    index = np.array([keys[g] for g in groups])
    size = len(keys)
    sums = np.bincount(index, weights=values, minlength=size)
    counts = np.bincount(index, minlength=size)
    draws = np.random.default_rng(seed).integers(0, size, size=(resamples, size))
    flat = (draws + size * np.arange(resamples)[:, None]).ravel()
    weights = np.bincount(flat, minlength=resamples * size).reshape(resamples, size)
    means = (weights @ sums) / (weights @ counts)
    low, high = np.percentile(means, [2.5, 97.5])
    return (float(low), float(high))


def share(hits: list[bool], groups: list[str]) -> dict[str, Any]:
    """A share with its sizes and both 95% intervals."""
    n = len(hits)
    if n == 0:
        return {"share": None, "images": 0, "gauges": 0}
    values = np.array(hits, dtype=float)
    return {
        "share": float(values.mean()),
        "hits": int(values.sum()),
        "images": n,
        "gauges": len(set(groups)),
        "gauge_bootstrap_95": gauge_bootstrap(values, groups),
        "wilson_95": wilson(values.sum(), n),
    }


def load_truth(labels: Path = LABELS) -> list[dict[str, Any]]:
    rows = read_rows(labels)
    groups = gauge_groups(rows)
    truth = []
    for row in rows:
        if row["eligible"] != "yes":
            continue
        lo, hi = float(row["min"]), float(row["max"])
        truth.append(
            {
                "image": row["id"],
                "status": row["status"],
                "value": float(row["value"]) if row["status"] == "value" else None,
                "min": lo,
                "max": hi,
                "gauge": groups[row["id"]],
                "sure": row["sure"] == "yes",
                "inferred_end": row["inferred_end"] == "yes",
                "uneven_scale": row["uneven_scale"] == "yes",
            }
        )
    return truth


def _error(label: dict[str, Any], prediction: dict[str, Any]) -> float | None:
    if prediction["status"] not in ANSWERED or prediction["value"] is None:
        return None
    return abs(prediction["value"] - label["value"]) / (label["max"] - label["min"])


SUBSETS: dict[str, Callable[[dict[str, Any]], bool]] = {
    "all": lambda label: True,
    "sure: yes": lambda label: label["sure"],
    "inferred_end": lambda label: label["inferred_end"],
    "without uneven_scale": lambda label: not label["uneven_scale"],
}


def score_design(
    truth: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> dict[str, Any]:
    """Every protocol metric for one design."""
    by_image = {p["image"]: p for p in predictions}
    if sorted(by_image) != sorted(label["image"] for label in truth):
        raise ValueError("the predictions do not cover the eligible images exactly")
    result: dict[str, Any] = {}
    values = [label for label in truth if label["status"] == "value"]
    for name, keep in SUBSETS.items():
        labels = [label for label in values if keep(label)]
        groups = [label["gauge"] for label in labels]
        preds = [by_image[label["image"]] for label in labels]
        errors = [_error(lab, p) for lab, p in zip(labels, preds, strict=True)]
        metrics: dict[str, Any] = {}
        for t in TOLERANCES:
            hits = [e is not None and e <= t for e in errors]
            metrics[f"accuracy_{t:.0%}"] = share(hits, groups)
        statuses = [p["status"] for p in preds]
        metrics["coverage"] = share([s in ANSWERED for s in statuses], groups)
        answered = sorted(e for e in errors if e is not None)
        metrics["median_error"] = answered[len(answered) // 2] if answered else None
        wrong = [e is not None and e > 0.02 for e in errors]
        metrics["confidently_wrong"] = share(
            [w and s == "ok" for w, s in zip(wrong, statuses, strict=True)], groups
        )
        metrics["flagged_wrong"] = share(
            [w and s == "low_confidence" for w, s in zip(wrong, statuses, strict=True)],
            groups,
        )
        metrics["abstained"] = share([s in ABSTAINED for s in statuses], groups)
        metrics["said_off_scale"] = share(
            [s in ("below_range", "above_range") for s in statuses], groups
        )
        result[name] = metrics
    outside = [
        label for label in truth if label["status"] in ("below_range", "above_range")
    ]
    groups = [label["gauge"] for label in outside]
    statuses = [by_image[label["image"]]["status"] for label in outside]
    result["off_scale"] = {
        "handled": share(
            [s == label["status"] for s, label in zip(statuses, outside, strict=True)],
            groups,
        ),
        "given_ok": share([s == "ok" for s in statuses], groups),
    }
    unreadable = [label for label in truth if label["status"] == "unreadable"]
    result["unreadable_images"] = {
        "given_ok": share(
            [by_image[label["image"]]["status"] == "ok" for label in unreadable],
            [label["gauge"] for label in unreadable],
        )
    }
    result["statuses"] = {
        s: sum(p["status"] == s for p in predictions)
        for s in sorted({p["status"] for p in predictions})
    }
    result["latency"] = latency([p["seconds"] for p in predictions])
    return result


def gate(
    truth: list[dict[str, Any]],
    a: list[dict[str, Any]],
    a0: list[dict[str, Any]],
) -> dict[str, Any]:
    """The release gate of D24, on the `value` images."""
    values = [label for label in truth if label["status"] == "value"]
    groups = [label["gauge"] for label in values]
    by_a = {p["image"]: p for p in a}
    by_a0 = {p["image"]: p for p in a0}

    def hit(label: dict[str, Any], p: dict[str, Any]) -> float:
        error = _error(label, p)
        return float(error is not None and error <= 0.02)

    diff = np.array(
        [hit(lab, by_a[lab["image"]]) - hit(lab, by_a0[lab["image"]]) for lab in values]
    )
    low, high = gauge_bootstrap(diff, groups)
    scores = score_design(truth, a)["all"]
    accuracy = scores["accuracy_2%"]["share"]
    wrong = scores["confidently_wrong"]["share"]
    conditions = {
        "better than A0": {
            "difference": float(diff.mean()),
            "interval_95": (low, high),
            "pass": low > 0,
        },
        "useful": {
            "accuracy_2%": accuracy,
            "threshold": GATE_ACCURACY,
            "pass": accuracy >= GATE_ACCURACY,
        },
        "honest": {
            "confidently_wrong": wrong,
            "threshold": GATE_CONFIDENTLY_WRONG,
            "pass": wrong <= GATE_CONFIDENTLY_WRONG,
        },
    }
    passed = all(c["pass"] for c in conditions.values())
    return {"conditions": conditions, "pass": passed}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def _pct(x: float | None) -> str:
    return "   -  " if x is None else f"{x:6.1%}"


def _line(name: str, s: dict[str, Any]) -> str:
    if s.get("share") is None:
        return f"  {name:<20}    -"
    lo, hi = s["gauge_bootstrap_95"]
    wl, wh = s["wilson_95"]
    return (
        f"  {name:<20}{_pct(s['share'])}  [{lo:.1%}, {hi:.1%}] gauges"
        f"  [{wl:.1%}, {wh:.1%}] Wilson  ({s['hits']}/{s['images']} images,"
        f" {s['gauges']} gauges)"
    )


def report(labels: Path = LABELS, out: Path = OUT) -> dict[str, Any]:
    """Score every finished run; print the results and write report.json."""
    truth = load_truth(labels)
    runs = {d: out / f"{d}.jsonl" for d in DESIGNS if (out / f"{d}.jsonl").exists()}
    results: dict[str, Any] = {"designs": {}}
    predictions = {d: _read_jsonl(path) for d, path in runs.items()}
    for design, preds in predictions.items():
        log = out / f"{design}.log.jsonl"
        starts = (
            sum(e["event"] == "start" for e in _read_jsonl(log)) if log.exists() else 0
        )
        scores = score_design(truth, preds) | {"runs_started": starts}
        results["designs"][design] = scores
        print(f"\n== {NAMES[design]} | runs started: {starts}")
        print(f" statuses: {scores['statuses']}")
        for subset in SUBSETS:
            m = scores[subset]
            print(f" {subset} (median error {_pct(m['median_error'])} FS)")
            for key in ("accuracy_1%", "accuracy_2%", "accuracy_5%", "coverage"):
                print(_line(key, m[key]))
            for key in (
                "confidently_wrong",
                "flagged_wrong",
                "abstained",
                "said_off_scale",
            ):
                print(_line(key, m[key]))
        print(" off-scale needles")
        print(_line("status right", scores["off_scale"]["handled"]))
        print(_line("given as ok", scores["off_scale"]["given_ok"]))
        print(" unreadable images")
        print(_line("given as ok", scores["unreadable_images"]["given_ok"]))
        lat = scores["latency"]
        if lat["median_ms"] is not None:
            print(
                f" latency after warm-up: median {lat['median_ms']:.0f} ms,"
                f" p90 {lat['p90_ms']:.0f} ms"
            )
    if "a" in predictions and "a0" in predictions:
        results["gate"] = verdict = gate(truth, predictions["a"], predictions["a0"])
        better, useful, honest = verdict["conditions"].values()
        low, high = better["interval_95"]
        print("\n== Release gate (D24), on the value images")
        print(
            f"  better than A0: A minus A0 at 2% FS {better['difference']:+.1%},"
            f" 95% gauge interval [{low:+.1%}, {high:+.1%}], needs above 0"
            f" -> {'pass' if better['pass'] else 'FAIL'}"
        )
        print(
            f"  useful: accuracy at 2% FS {useful['accuracy_2%']:.1%},"
            f" needs at least {GATE_ACCURACY:.0%}"
            f" -> {'pass' if useful['pass'] else 'FAIL'}"
        )
        print(
            f"  honest: confidently wrong {honest['confidently_wrong']:.1%},"
            f" needs at most {GATE_CONFIDENTLY_WRONG:.0%}"
            f" -> {'pass' if honest['pass'] else 'FAIL'}"
        )
        release = "non-experimental" if verdict["pass"] else "experimental"
        print(f"  v0.1 is released as {release}")
    (out / "report.json").write_text(json.dumps(results, indent=1) + "\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.run_test")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="read the test images with one design, once")
    p_run.add_argument("design", choices=sorted(DESIGNS))
    p_run.add_argument("--images", default=str(IMAGES))
    p_run.add_argument("--models", default=None, help="folder of Design A's ONNX files")
    p_fetch = sub.add_parser("fetch", help="download the test images from Commons")
    p_fetch.add_argument("dest")
    sub.add_parser("report", help="score every finished run")
    args = parser.parse_args()
    if args.command == "run":
        if args.models:
            os.environ["GAUGELENS_MODELS"] = args.models
        print(f"predictions: {run(args.design, Path(args.images))}")
    elif args.command == "fetch":
        print(f"{fetch(Path(args.dest))} images, each the file that was labeled")
    else:
        report()


if __name__ == "__main__":
    main()
