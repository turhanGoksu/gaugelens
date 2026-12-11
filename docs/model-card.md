---
license: apache-2.0
library_name: onnx
pipeline_tag: keypoint-detection
base_model: ustc-community/dfine-small-coco
base_model_relation: finetune
tags:
  - gauge-reading
  - analog-gauge
  - industrial-inspection
  - d-fine
  - heatmap
  - onnx
---

# gaugelens dial reader

These two ONNX models read an analog dial gauge from a photo. They are the
default reader of the [gaugelens](https://github.com/turhanGoksu/gaugelens)
Python library (Design A), and they run on a CPU with ONNX Runtime.

> **Experimental.** On a pre-registered test set of real photos, the reader
> got 52.6% of readings within 2% of full scale. The project's own release
> gate asked for 60%, so v0.1 is released as experimental. Check its readings
> before you rely on them.

## Use

```bash
pip install gaugelens
```

```python
import gaugelens

reading = gaugelens.read("photo.jpg", min=0, max=10, unit="bar")
print(reading.status, reading.value, reading.unit)
```

- **Scale:** pass `min`, `max` and `unit` as printed on the dial. The
  reader needs them.
- **Status:** every reading has one: `ok`, `low_confidence`, `below_range`,
  `above_range`, `unreadable` or `no_gauge`. Use `value` only with the
  status.
- **Models:** the library downloads this repository at a pinned revision and
  checks each file's SHA-256. To run offline, put both files in a folder and
  pass `models="that/folder"`.

## Files

| File | Model | Input | Output |
|---|---|---|---|
| `dial_detector.onnx` (41 MB) | D-FINE small, fine-tuned | `pixel_values`: 1×3×640×640 float32, RGB in [0, 1], the whole photo stretched to a square | `scores`: 1×300×5 after the sigmoid, for the classes dial, center, tip, min, max. `boxes`: 1×300×4 as normalized (cx, cy, w, h). |
| `point_heatmaps.onnx` (61 MB) | ResNet-18 with three upsampling layers, in the style of SimpleBaseline (Xiao et al., 2018) | `image`: 1×3×256×256 float32, a crop of the dial with ImageNet normalization | `heatmaps`: 1×4×64×64, one map each for the needle pivot, the needle tip, the min mark and the max mark |

| File | SHA-256 |
|---|---|
| `dial_detector.onnx` | `ab70fc0e5162478b64c583c86e6f59a988d6f1e5822cb9209a8ca6b4acb8a7b3` |
| `point_heatmaps.onnx` | `b0b918cd0228e589be736953ebe79640ea768d08eb233c0cfe33ffe9336c8436` |

Both files are ONNX opset 17. Each export was checked against its PyTorch
model after training.

## How a photo is read

1. **Find the dial.** The detector finds dials, and the reader keeps the one
   with the highest score. If no dial scores 0.3 or more, the status is
   `no_gauge`.
2. **Crop it.** The dial's box is enlarged 1.3 times, cut out of the photo
   and scaled to 256×256.
3. **Find the four points.** The heatmap model finds the pivot, the tip and
   the two end marks. Each point is the peak of its heatmap, refined below
   one pixel.
4. **Turn the points into a reading.**
   - Seen from the pivot, the two marks set the scale, and the tip gives the
     value. The scale is assumed linear, and the photo is assumed to show
     the dial from the front.
   - A needle up to 1% of full scale past an end mark reads as that mark.
     Further out, it is `below_range` or `above_range`.
5. **Flag doubtful readings.** If the weakest of the four heatmap peaks is
   below 0.54, an in-range reading is `low_confidence` and keeps its value.

The library's
[`gaugelens/reader.py`](https://github.com/turhanGoksu/gaugelens/blob/main/src/gaugelens/reader.py)
holds these steps, with the same code that measured the models.

## Training

- **Dial detector:**
  - It starts from
    [`ustc-community/dfine-small-coco`](https://huggingface.co/ustc-community/dfine-small-coco)
    at commit `f79e65b5`.
  - It learned the dial and each point as a small box.
- **Heatmap model:**
  - Its ResNet-18 starts from torchvision's ImageNet weights
    (`IMAGENET1K_V1`).
  - Its training crops come from the labeled dial boxes. They were shifted,
    scaled and turned by up to 30° at random.
- **Data:**
  - 20,000 synthetic photos from the gaugelens generator: dials drawn with
    exact labels, placed on CC0 photos from Poly Haven, then put through a
    simulated camera.
  - The 563 real photos listed under *Training data and attribution*
    below. They are split by scene between training and validation. Each
    training pass repeats them, so they make up about a quarter of what the
    models see.
- **Compute:** one Kaggle Tesla T4 GPU, with PyTorch 2.11. The detector
  trained for 180 minutes, when its time cap was reached. The heatmap model
  trained for 153 minutes, until its validation loss stopped improving.

## Evaluation

**Test set v1:**
- 149 Wikimedia Commons photos of 138 gauges, labeled by the author.
- It was collected, labeled and frozen together with the evaluation
  protocol, before any design read it. Each design read it once.
- No training or dev photo is a near-copy of a test photo. This was
  checked by perceptual hash.

**Results** on the 137 photos with a readable value. The brackets are 95%
intervals from a bootstrap over gauges. "FS" is full scale, from `min` to
`max`.

| Measure | Result |
|---|---|
| Within 2% FS | **52.6%** [44.1, 60.9] |
| Confidently wrong: `ok` but more than 2% FS off | 9.5% [5.1, 14.7] |
| Flagged wrong: `low_confidence` and more than 2% FS off | 21.2% |
| Abstained | 2.2% |
| Median error | 1.1% FS |
| Time per photo | 0.39 s, one CPU thread of an Apple M3 |

**Compared with the other designs** on the same photos, within 2% FS:
- a classical computer-vision baseline: 0.7%;
- Grounding DINO with SAM 2.1, no training: 6.6%;
- the vision-language model Qwen3.5-9B: 12.4%. It was confidently wrong on
  84.7% of the photos.

The predictions, the protocol and the full report are in the
[gaugelens repository](https://github.com/turhanGoksu/gaugelens/tree/main/evaluation/test_set_v1).

## Limitations

- **Needles at rest:** a needle resting on its stop pin, at or just below
  the minimum, is the main weakness.
  - In 69 of the 137 test photos the needle is at the minimum.
  - The reader got 29 of them within 2% FS.
  - It called 19 of them below or above the range.
- **Scales it learned poorly:**
  - **Unprinted start:** when the first mark has no number, the reader may
    put the minimum on the first printed number.
  - **Blood pressure gauges:** it reads them about 15–20 mmHg low, and with
    high confidence.
  - **Two scales on one face:** it can mix them up.
- **Geometry:**
  - The reader assumes a frontal view and a linear scale.
  - A steep camera angle, or a nonlinear scale, gives a wrong value.
- **One dial per photo:** only the most confident dial is read.
- **Known range only:** the reader does not read the numbers on the dial.
  A wrong `min` or `max` gives a wrong value.
- **Not for safety decisions:** the model is not certified for any use
  where a wrong reading could hurt people or equipment. A person should
  check such readings.

## Training data and attribution

The real training photos come from two Roboflow Universe datasets, used
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

| Dataset | Author | Version | Photos used |
|---|---|---|---|
| [keypoints](https://universe.roboflow.com/project-kaqwa/keypoints-4lma6) | project-kaqwa | 1 (2023-04-12) | 445 |
| [gauge reader](https://universe.roboflow.com/computer-vision-ygqpn/gauge-reader-idem4) | computer-vision-ygqpn | 11 (2024-07-23) | 118 |

Left out were photos of a gauge from a dev set, near-copies of a test
photo, stock-footage frames and catalog images. The
[selection](https://github.com/turhanGoksu/gaugelens/tree/main/evaluation/train_roboflow)
lists every photo and why it was kept or left out.

**Other sources:**

| Source | License |
|---|---|
| Synthetic scenes, background photos from [Poly Haven](https://polyhaven.com) | CC0 |
| D-FINE weights, [`ustc-community/dfine-small-coco`](https://huggingface.co/ustc-community/dfine-small-coco) | Apache-2.0 |
| ResNet-18 ImageNet weights, distributed with [torchvision](https://github.com/pytorch/vision) | BSD-3-Clause, torchvision's license |

## License

The two model files are released under Apache-2.0. Use of the training
photos requires the attribution above, as CC BY 4.0 asks.
