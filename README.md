# gaugelens

Read analog dial gauges (pressure, temperature, …) from photos. Every reading
comes with an explicit status (`ok`, `low_confidence`, `below_range`,
`above_range`, `unreadable`, `no_gauge`); the library never returns a number
without one.

> **Experimental.** On a pre-registered test set of real photos, gaugelens
> 0.1 read 52.6% of gauges within 2% of full scale. The project set itself a
> release gate of 60%, and this version misses it. Check its readings before
> you rely on them, and read [Limitations](#limitations).

## Install and read

```bash
pip install gaugelens
```

```python
import gaugelens

reading = gaugelens.read("photo.jpg", min=0, max=10, unit="bar")
if reading.status == "ok":
    print(reading.value, reading.unit)
else:
    print(reading.status, reading.notes)
```

- **The scale is required.** Pass `min`, `max` and `unit` as printed on the
  dial, with `unit=""` if it has none. A missing or invalid range raises
  `ValueError` instead of guessing
  ([why](https://github.com/turhanGoksu/gaugelens/blob/main/docs/decisions.md#d1--reading-mode-for-v01-2026-10-08)).
- **The models download once.** The first call downloads about 100 MB of
  ONNX models from
  [Hugging Face](https://huggingface.co/Turhan123/gaugelens-dial-reader).
  The download is pinned to one revision and checked by SHA-256. Later calls
  run offline.
- **CPU only.** The models run with ONNX Runtime; there is no PyTorch and no
  GPU. A photo takes about 0.15 s on an Apple M3, or 0.4 s on one thread.
- **Many photos:** load the models once with `reader = gaugelens.DialReader()`,
  then call `reader.read(photo, 0, 10, "bar")` for each photo.
- **Image types:** a file path, an RGB numpy array (not OpenCV's BGR) or a
  PIL image. Photos are turned upright by their EXIF tag.
- **Offline install:** put `dial_detector.onnx` and `point_heatmaps.onnx` in
  a folder. Pass it as `models=`, or set `GAUGELENS_MODEL_DIR`.

## Statuses

| Status | Meaning | `value` |
|---|---|---|
| `ok` | The needle was read on the scale. | set |
| `low_confidence` | Read, but the model was unsure of a point. Check it. | set |
| `below_range` / `above_range` | The needle is more than 1% of full scale past an end mark. | `None` |
| `unreadable` | A dial was found, but its points define no scale. | `None` |
| `no_gauge` | No dial was found. | `None` |

A reading also holds what the model found. `box` is the dial, and `points`
holds the needle pivot, the needle tip and the two end marks. `peaks` gives
the model's certainty for each point. Use them to draw the result or to
debug it.

## Scope of v0.1

- One circular gauge per photo, with one needle and a linear scale. If a
  photo has several dials, the most clearly seen one is read.
- **Known range:** you give `min`, `max` and `unit`. Optionally, you can
  also give `min_angle` and `max_angle`, the clock angles of the end marks
  seen from the pivot.
- The view is assumed to be roughly frontal.

## What this project measures

When is a general vision-language model good enough to read a gauge, and
when do you need a specialized pipeline? Four designs were compared on the
same real-photo test set. The set and its evaluation protocol were frozen
before any design read it.

| Design | Approach |
|---|---|
| A0 | Classical computer vision, no learning |
| **A** | **A trained dial detector (D-FINE) and a heatmap model find four points. Geometry turns them into a reading. This is the library's reader.** |
| B | Foundation models without training: Grounding DINO and SAM 2.1 |
| C | A vision-language model (Qwen3.5-9B) asked for the reading |

### Results

The test set holds 149 Wikimedia Commons photos of 138 gauges, labeled by
the author. The table covers the 137 photos with a readable value. The
brackets are 95% intervals from a bootstrap over gauges. "FS" means full
scale, from `min` to `max`.

| Design | Within 2% FS | Confidently wrong | Abstained | Median error | Time per photo |
|---|---|---|---|---|---|
| A0 | 0.7% [0.0, 2.2] | 9.5% | 63.5% | 43.0% FS | 0.19 s, CPU |
| **A** | **52.6% [44.1, 60.9]** | **9.5% [5.1, 14.7]** | 2.2% | **1.1% FS** | 0.39 s, one CPU thread |
| B | 6.6% [2.9, 10.9] | 23.4% | 58.4% | 21.2% FS | 9.5 s, CPU |
| C | 12.4% [7.3, 18.1] | 84.7% | 0.0% | 13.8% FS | 3.7 s, two T4 GPUs |
| C, without the range | 10.9% [5.8, 16.8] | 88.3% | 0.0% | 17.3% FS | 5.9 s, two T4 GPUs |

- **Confidently wrong** means a reading given as `ok` but more than 2% FS
  off. Design A flagged another 21.2% of the photos as `low_confidence`, and
  those readings were wrong. It did not present them as sure.
- **The release gate,** fixed before the run, has three conditions:
  - beat A0: passed, by 51.8 points;
  - read at least 60% within 2% FS: **failed**, with 52.6%;
  - be confidently wrong on at most 10%: passed, with 9.5%.

  So v0.1 is released as experimental.
- **The vision-language model** answered every photo with a number,
  including the 9 needles that were off the scale.

The [results folder](https://github.com/turhanGoksu/gaugelens/tree/main/evaluation/test_set_v1/results)
has every prediction and the full report. The
[decision log](https://github.com/turhanGoksu/gaugelens/blob/main/docs/decisions.md)
(D25) covers the run.

## Limitations

- **Needles at rest:** a needle resting at or just below the minimum is the
  main weakness. In 69 of the 137 test photos the needle was at the minimum.
  Design A read 29 of them within 2% FS, and it called 19 of them below or
  above the range.
- **Unprinted start:** when the first mark of a scale has no number, the
  reader may take the first printed number as the minimum.
- **Blood pressure gauges** read about 15–20 mmHg low, with high confidence.
- **Two scales on one face** can be mixed up.
- **Steep camera angles** and **nonlinear scales** give wrong values.
- **Library versions:** readings move slightly with the versions of OpenCV
  and ONNX Runtime. With OpenCV 5.1 instead of 5.0, 88 of 97 MeasureBench
  readings moved by less than 0.2% FS and no score changed. An uncertain
  (`low_confidence`) reading can move by several percent.
- **Safety:** do not use a reading for a safety decision without a person
  checking it.

## The other designs

They ship in the package so that the comparison can be reproduced:
- `gaugelens.classical.read_classical` is A0. It needs no extra.
- `gaugelens.foundation.FoundationReader` is B. Install it with
  `pip install "gaugelens[foundation]"`, which brings PyTorch.
- `gaugelens.vlm` is C. Install it with `pip install "gaugelens[vlm]"`; it
  needs a GPU.

## Synthetic data

The generator renders gauges with exact labels
(`pip install "gaugelens[synth]"`):

```bash
python -m gaugelens.synth download-backgrounds data/backgrounds
python -m gaugelens.synth generate data/synthetic/dev --split dev --count 1000 \
    --backgrounds data/backgrounds --workers 8
```

Train and dev sets use disjoint seeds and disjoint background photos (D7).

## Documentation

- [Design decisions](https://github.com/turhanGoksu/gaugelens/blob/main/docs/decisions.md)
- [Evaluation protocol](https://github.com/turhanGoksu/gaugelens/blob/main/docs/evaluation-protocol.md)
  and [labeling guideline](https://github.com/turhanGoksu/gaugelens/blob/main/docs/labeling-guideline.md)
- [Test set v1](https://github.com/turhanGoksu/gaugelens/tree/main/evaluation/test_set_v1)
- [Model card](https://huggingface.co/Turhan123/gaugelens-dial-reader)
- [Prior art and license survey](https://github.com/turhanGoksu/gaugelens/blob/main/docs/prior-art-and-licenses.md)

## Credits

- **Training photos:** the real photos come from two Roboflow Universe
  datasets, used under CC BY 4.0:
  - [keypoints](https://universe.roboflow.com/project-kaqwa/keypoints-4lma6)
    by project-kaqwa;
  - [gauge reader](https://universe.roboflow.com/computer-vision-ygqpn/gauge-reader-idem4)
    by computer-vision-ygqpn.
- **Dial detector:** it is fine-tuned from
  [D-FINE small](https://huggingface.co/ustc-community/dfine-small-coco)
  (Apache-2.0).
- **Synthetic scenes:** they use CC0 background photos from
  [Poly Haven](https://polyhaven.com), downloaded on demand.
  `data/backgrounds/manifest.json` lists each asset and its authors.

## License

- **The library:** Apache-2.0.
- **The models:** Apache-2.0. The model card lists the attribution their
  training data asks for.
- **Dependencies:** every default dependency is Apache-2.0-compatible.
  Models with restrictive licenses are used for evaluation only and are
  never defaults.
