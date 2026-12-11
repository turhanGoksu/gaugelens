# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). While the version is 0.x, minor
releases may change the API.

A released version is never changed: fixes ship as a new version.

## [Unreleased]

## [0.1.0] - 2026-12-11

First release, **experimental**. `gaugelens.read()` reads a dial gauge with
Design A. On test set v1 it read 52.6% of the photos within 2% of full
scale, short of the 60% the release gate asks for (D24, D25).

### Added

- Project skeleton: `src/` layout, Apache-2.0 license, CI (lint, tests on
  Python 3.11 and 3.14, wheel build and install check).
- `gaugelens.geometry`: needle angle <-> value on a linear circular scale
  (clock-convention angles, scales that cross 12 o'clock, dead-zone split into
  `below_range` / `above_range`, provisional 1% FS edge margin).
- `gaugelens.synth` (`[synth]` extra): 2D procedural dial renderer with exact
  labels (value, center, needle tip, min/max marks, bbox). Randomizes range,
  unit, sweep, ticks, colors, needle and bezel; RGBA output for a later
  capture stage.
- Capture stage (`gaugelens.synth.capture`): places a dial in a scene
  through one homography (camera tilt, roll, distance), then adds glare,
  shadow, lighting changes, blur, noise, and JPEG compression. Keypoints go
  through the same homography, and the shooting conditions are recorded in
  the labels.
- Backgrounds (`gaugelens.synth.backgrounds`): procedural patterns plus CC0
  photos from Poly Haven, downloaded with `download_polyhaven()` into a
  folder with a source/license manifest.
- Dataset writer and CLI (`python -m gaugelens.synth`): `download-backgrounds`
  and `generate`. A dataset folder holds `images/`, `labels.jsonl` and
  `dataset.json`; scenes depend only on their seed, so parallel workers write
  identical files. Train and dev use disjoint seeds and disjoint background
  photos.
- Design A0, the classical baseline (`gaugelens.classical.read_classical`):
  - Hough circle: the precise ALT variant, with the classic one as fallback.
  - Tilt correction: the face is filled between Canny edges, an ellipse is
    fitted to it, and the ellipse is stretched back into a circle.
  - Polar unwrap; the needle is found in the middle band.
  - Scale ends from the major ticks and the widest empty gap.
  - Every outcome has a status.
- Dev evaluation runner (`python -m evaluation.run_dev`): error in % of full
  scale, share within 1/2/5% FS, confidently wrong readings, abstentions,
  out-of-range handling, and a breakdown by camera tilt.
- Test-set tooling:
  - `python -m evaluation.commons` collects Wikimedia Commons candidates by
    metadata only (license, format, size) and skips files whose readings
    MeasureBench publishes.
  - `python -m evaluation.label_tool` writes a local labeling page; labels
    stay in the browser until exported as CSV.
- Labeling guideline and evaluation protocol drafts
  (`docs/labeling-guideline.md`, `docs/evaluation-protocol.md`): ±2% of full
  scale is the primary tolerance. They are frozen together with the first
  test labels.
- Prior-art and license survey (`docs/prior-art-and-licenses.md`) and the
  design decision log (`docs/decisions.md`).
- Test set v1 (`evaluation/test_set_v1`): 487 Wikimedia Commons candidates
  labeled by the author, 149 eligible, with a re-labeling agreement check and
  a card.
- Real dev sets, each with a downloader and a card:
  - MeasureBench dial gauges (`evaluation/dev_measurebench`): 97 eligible
    photos (D14).
  - Aalborg pump station videos (`evaluation/dev_aalborg`): 32 labeled
    frames of seven gauges (D15).
  - `evaluation.dedup` checks both against the test set by perceptual hash.
- The dev runner reads the real sets: `python -m evaluation.run_dev
  measurebench`, `aalborg` and `aalborg-static`. It adds:
  - scoring against an interval of accepted readings;
  - the share of in-range needles reported as off the scale;
  - a stability check over every frame of the videos whose needle does not
    move.
- Real training data for Design A (`evaluation/train_roboflow`): 563 images
  from two Roboflow Universe datasets, kept by the rules of D16. The
  `evaluation.roboflow` module lists, downloads and selects them.
- `gaugelens.points`: a reading from four points on a dial (needle pivot,
  needle tip, min mark, max mark), shared by every way of finding them.
- Design A training (`training/`, D17):
  - one sample format for synthetic and Roboflow images, split by scene;
  - trainers for the three ways: D-FINE with points as boxes, heatmaps on
    dial crops, and Keypoint R-CNN;
  - each run exports ONNX and checks it against PyTorch;
  - a Kaggle notebook (`notebooks/design_a_kaggle.ipynb`);
  - `python -m evaluation.run_dev ... --method way1|way2|way3` reads the
    ONNX files on CPU.
- Synthetic generator revision 2 (D19), with optional variety (`--variety`,
  off by default):
  - with it, some dials print no number at the min mark (a blank, a box or
    a dot), and some turn their scale within the face;
  - without it, every seed renders exactly as in revision 1;
  - `dataset.json` records the revision and the setting.
  Training with the variety, plus crops turned by any angle, read the dev
  set worse, so neither is the default.
- Design A reports `low_confidence` when a heatmap peak is below 0.54 (D20).
  Readings keep their value, and the reader records the four peaks.
- The edge margin is settled at 1% FS (D21), chosen on the dev set.
- Design B (`gaugelens.foundation`, `foundation` extra, D22): Grounding DINO
  finds the dial and SAM 2.1 the face and needle, with no training; the scale
  ends come from the widest gap in the tick ring.
  `python -m evaluation.run_dev ... --method b` runs it.
- Design C (`gaugelens.vlm`, `vlm` extra, D23): a vision-language model reads
  the gauge from a question that gives the range, and answers in JSON.
  Qwen3.5-9B runs on a GPU (`notebooks/design_c_kaggle.ipynb`); Gemini's
  free tier is a reference, sent public dev photos only.
  `run_dev ... --method c` / `gemini` run them; `c_auto` / `gemini_auto`
  ask without the range. On the dev sets C reads less well than Design A
  and never abstains, so its wrong readings are all confident.
- `run_dev --saved` scores the predictions file of an earlier run again, such
  as one made on Kaggle. Gemini's answers are saved as they arrive, so a
  stopped run resumes.
- The release gate (D24) and the frozen evaluation protocol.
  `evaluation/run_test.py` runs each design on test set v1 once. It refuses
  to run before the freeze, with uncommitted changes, or twice. It scores
  the runs with intervals from a bootstrap over gauges and applies the
  gate.
- Designs B and C load the model revisions they were measured with, and the
  test runner checks Design A's ONNX files by SHA-256.
- Test set v1 results (D25), with every design's predictions in
  `evaluation/test_set_v1/results/`. Design A reads 52.6% of the test
  photos within 2% FS and is confidently wrong on 9.5%. It misses the
  release gate's 60%, so v0.1 is released as experimental.
- `gaugelens.read(image, min, max, unit)` and `gaugelens.DialReader` bring
  Design A into the library: two ONNX models on the CPU, loaded once.
  - Inputs:
    - A missing or invalid range or unit raises an error (D1).
    - `min_angle` and `max_angle` may give the end marks' angles.
    - The image can be a path, an RGB array or a PIL image. Photos are
      turned upright by their EXIF tag.
  - A photo without a dial reads as `no_gauge`.
  - The models come from a folder (`models=` or `GAUGELENS_MODEL_DIR`), or
    else are downloaded once from Hugging Face
    ([`Turhan123/gaugelens-dial-reader`](https://huggingface.co/Turhan123/gaugelens-dial-reader),
    pinned to one revision). Each file must match the SHA-256 of the file
    that was measured.
- Model card for the Hugging Face repository (`docs/model-card.md`): the
  files, how a photo is read, training, the test results, limitations and
  the CC BY 4.0 attribution of the training photos.
- The trainers and the dev runner call the library's code
  (`gaugelens.decode`, `gaugelens.preprocess`, `gaugelens.reader`).
  - On all 1,129 dev images, the library gives exactly the readings the dev
    runs recorded, when it runs as they did: on one thread, with the same
    ONNX Runtime and OpenCV.
  - Other versions move readings slightly. With OpenCV 5.1 instead of 5.0,
    88 of 97 MeasureBench readings moved by less than 0.2% FS, and no
    MeasureBench score changed.
  - The dev runner still records a photo without a dial as `unreadable`, as
    the frozen protocol measured it.

[Unreleased]: https://github.com/turhanGoksu/gaugelens/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/turhanGoksu/gaugelens/releases/tag/v0.1.0
