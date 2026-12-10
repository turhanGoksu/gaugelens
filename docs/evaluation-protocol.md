# Evaluation protocol (pre-registered)

_Status: frozen on 2026-12-09, before any system ran on the test images.
The test-set v1 labels were committed first. Nothing here was chosen by
looking at the test set. A change after the freeze is listed under
Amendments, with its date and reason._

## Data

- **Test set v1:** Wikimedia Commons photos (D10). The user labels
  eligibility and readings following `docs/labeling-guideline.md`. Labels,
  image SHA-256 hashes, and attributions are committed before any system
  runs on the images.
- Every design configuration runs on the test set **once**. Results are
  reported as they come out, including failures.
- All tuning and every decision uses the synthetic dev set and the real dev
  set (Aalborg, MeasureBench dial images), never the test set.

## Inputs

Every design receives the image, `min`, `max`, and `unit` (D8). No mark
angles are given. Design C is also run without the range, as a separate,
labeled row.

## Designs and where they run

- **The default design is A** (way 2 with `low_confidence` and the 1% FS edge
  margin), chosen on the dev sets (D18, D23). The test run measures it; it
  does not choose it.
- A0, A and B run on the author's machine, on CPU.
- C (Qwen3.5-9B) runs on Kaggle, because it needs a GPU (D24):
  - the notebook downloads the test images from the Commons URLs in
    `sources.csv` and checks their SHA-256;
  - it reads only the inputs (image, `min`, `max`, `unit`), never the
    readings, and writes predictions;
  - the predictions are scored on the author's machine with the other
    designs.
- Gemini, the dev-set reference of D23, is not run on the test set.
- A run that stops for a technical reason, such as running out of memory or
  a dropped connection, may be run again unchanged. Every such rerun is
  reported.

## How the run is made

`evaluation/run_test.py` runs and scores the test set; it is part of this
frozen commit.

- `run <design>` gives the design only its inputs and writes its
  predictions to `runs/test/<design>.jsonl`. It refuses to start:
  - before this protocol is frozen;
  - with uncommitted changes;
  - when the design already has predictions.

  Every start and finish is logged with the commit, the platform, the
  latency and the peak memory, so a rerun shows.
- The models are fixed:
  - A's two ONNX files by SHA-256 (in `run_test.py`);
  - B's Grounding DINO and SAM 2.1 by Hugging Face revision
    (`gaugelens.foundation`);
  - C's Qwen3.5-9B by revision (`gaugelens.vlm`).

  These are the files and revisions measured on the dev sets.
- `report` scores every finished run by the metrics below and applies the
  release gate.

## Accuracy

Images with label status `value`:

| Metric | Definition |
|---|---|
| **Accuracy at 2% (primary)** | Share read within ±2% of full scale with status `ok` or `low_confidence`. Abstentions count as misses. |
| Accuracy at 1% and 5% | The same at ±1% and ±5% FS. |
| Coverage | Share answered with a number. |
| Median error | Median absolute error in % FS over answered images. |

## Failure behavior

| Metric | Definition |
|---|---|
| **Confidently wrong (headline failure)** | Status `ok` with error above 2% FS, as a share of the `value` images. |
| Flagged wrong | Status `low_confidence` with error above 2% FS. |
| Abstained | Status `unreadable` or `no_gauge` on `value` images. |
| Off-scale handled | For images labeled `below_range` / `above_range`: share with the matching status, and share given as `ok`, which is the worst case. |
| Number for an unreadable image | For images labeled `unreadable`: share that received status `ok`. |

## Label noise

- Labels marked `sure: no` are kept. Results on the `sure: yes` subset are
  reported as a robustness check.
- Labels with an end value that is not printed on the dial (`inferred_end`,
  guideline rule 6) are kept and reported as their own subset.
- A 10% relabel, done at least one day later, gives the intra-rater
  agreement: identical status, and readings within ±2% FS.

## Scale shape

Gauges labeled `uneven_scale` (guideline rule 4, D12) stay in the test set.
Every accuracy metric is also reported without them, because a reader that
spaces values evenly between min and max has a built-in error on these
dials.

## Uncertainty

Every share comes with its sample size, counted both in images and in
gauges, and a 95% confidence interval.

- Some gauges appear in more than one photo (marked `same gauge` in the
  label notes, D13). Their photos are not independent, so intervals come
  from a bootstrap that resamples gauges: all photos of a gauge are drawn
  together. 10,000 resamples, percentile interval, seed 20261209.
- The Wilson interval over images is reported next to it for reference.

## Speed, size, cost

- Latency per image at batch size 1, after warm-up (the first image is left
  out): median and p90.
  - A0, A and B are measured on CPU, on the author's machine.
  - C is measured on two Kaggle T4 GPUs.
- Model size on disk and peak memory (for C, also peak GPU memory).
- Cost per 1,000 images: API price (free tiers noted with their rate
  limits) and an estimate of local compute.
- Every number is reported with its platform, library versions, and model
  revisions.

## Open items

- **settled:** the edge margin is 1% FS (D21), chosen on the dev set by a
  rule written before the counts.
- **settled:** the release gate (D24). v0.1 is released as non-experimental
  only if A, on the 137 `value` images:
  1. is better than A0 on accuracy at 2%: the 95% gauge-bootstrap interval of
     the paired difference lies above zero;
  2. reaches accuracy at 2% of at least 60%;
  3. is confidently wrong on at most 10%.

  The measured shares decide, and their intervals are reported next to them.
  If A fails, v0.1 is released marked experimental, with the results as they
  came out.

## Amendments

1. **2026-12-10: the test images reach Kaggle as a private dataset.**
   - **What happened:** the first Kaggle run of C stopped while downloading:
     Commons served a different file for `commons_30181445`. Checked from the
     author's machine, 3 of the 149 files differ: `commons_30181445`,
     `commons_41435159` and `commons_89276377`.
   - **Why:** the originals on Commons are unchanged (the same upload and
     SHA-1). Wikimedia re-rendered their 1920-pixel thumbnails, and the
     thumbnails are the files that were labeled.
   - **No test image was read:** the runner stopped before its first start
     was logged.
   - **Change:** the author uploads the 149 labeled files, images only, as a
     private Kaggle dataset. The notebook reads them from there, and the
     runner still checks each SHA-256. This replaces the download from
     Commons under "Designs and where they run", and D24's "nothing is
     uploaded from the author's machine".
   - **Unchanged:** the runner, the models, the metrics and the gate. The
     images are public on Commons; the dataset is private, so they are not
     passed on to anyone.
