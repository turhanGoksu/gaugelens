# Design Decisions

Each decision records what was decided, why, and when. Decisions are revisited only with new data, never with test-set results.

## D1 — Reading mode for v0.1 (2026-10-08)

**Decision:** v0.1 supports known-range mode only.
- `min`, `max`, and `unit` are required.
- The angles of the min/max scale marks are optional.
- Calling `read()` without a range raises a `ValueError` with a clear message.

**Why:** In auto-range mode, an OCR error produces a large error that still looks confident. Example: on a 0–10 bar gauge reading 5 bar, if OCR reads "10" as "16", the reported value becomes 8 bar, which is 30% FS off. A missing input should fail loudly instead of returning a number.

**Exception vs. status:**
- Missing or invalid caller input → exception (the caller's bug).
- Outcomes that depend on the image → status (`ok`, `low_confidence`, `unreadable`, `no_gauge`).

**Auto-range:** not part of the v0.1 API. It is measured only as Design C without the range in the prompt; that result informs the v0.2 decision.

## D2 — Test sets across versions (2026-10-08)

**Decision:** every release that changes a model gets a fresh test set.
- The new test set uses new photos and the same labeling guideline.
- Labels are committed before any system runs on it, and it is run once.
- Older test sets are reported separately as "seen" regression sets. They are never used as headline numbers.

**Why:** a test set stops being an unbiased measurement once results on it have been seen. Later versions also need different data, such as gauges with readable scale numbers for auto-range or 7-segment displays. A test set sealed today would lock in today's data distribution.

## D3 — Core dependencies (2026-10-08)

**Decision:** the core install contains `numpy`, `opencv-python-headless`, `onnxruntime`, and `huggingface-hub`. After `pip install gaugelens`, the default reader (Design A, ONNX) works with no extra.

**Why:** a default that requires an extra fails on first use. ONNX Runtime is small compared with PyTorch. PyTorch is needed only for training (on Kaggle) and for Designs B and C (extras).

**Extras:** `[synth]`, `[foundation]`, `[vlm]`, and `[demo]` are each added in the commit that introduces their code. Training dependencies are never an extra; they live in `training/requirements.txt`.

**Revisit if:** a core dependency becomes a problem, for example missing wheels on a platform or install size.

## D4 — Angle convention and needles outside the scale (2026-10-08)

**Angle convention:** clock convention.
- 0° points to 12 o'clock and angles grow clockwise.
- Pixel y points down.
- Values increase clockwise from the min mark to the max mark. Counterclockwise scales are out of scope for v0.1.

**Outside the scale:** the dead zone between the max mark and the min mark is split in half.
- The half next to the max mark counts as above the range; the half next to the min mark counts as below it.
- An exact tie counts as above, because missing an overpressure is the worse error.
- A needle more than an edge margin beyond an end mark gets `value=None` and status `below_range` or `above_range`.
- Within the margin, the value is clamped to the end mark. This covers measurement noise, for example a needle resting on zero.

**Why:**
- Clamping would report 10 bar on a 0–10 bar gauge whatever the real overpressure is. That is a confidently wrong reading in exactly the case that matters most for safety.
- Extrapolating reports a number the gauge is not calibrated for.

**Status set:** `ok`, `low_confidence`, `unreadable`, `no_gauge`, `below_range`, `above_range`.

**Edge margin:** the provisional default is 1% FS. The final value is chosen on the dev set together with the tolerances.

## D5 — Synthetic renderer (2026-10-08)

**Decision:** the v0.1 generator is a 2D procedural renderer (Pillow). It ships in the library as `gaugelens.synth` behind the `[synth]` extra.

**Why:**
- It is fast on CPU and runs on Kaggle and in CI.
- Its code is Apache-2.0 and unit-testable.
- Labels are exact by construction.

**Later:** a 3D renderer (Blender) is added only if the data calls for it. That means the measured synthetic→real gap stays large after 2D realism improvements made one change at a time.
- It would be a separate tool outside the library. Blender renders are free to use, but published bpy scripts must be GPL-compliant.
- SyncG (Blender-rendered) can serve as a 3D comparison if its license allows.

## D6 — Backgrounds for synthetic scenes (2026-10-08)

**Decision:** backgrounds mix procedural patterns with CC0 photos from Poly Haven. By default 70% of scenes use a photo and 30% a procedural pattern.
- 30 panoramas of industrial indoor scenes (tonemapped JPG). Crops come from their middle band, where the panorama projection distorts least.
- 59 surface textures: metal, concrete, plaster, and brick.

**Why:**
- The photos give realistic industrial context under the cleanest license (CC0).
- The procedural share keeps a model from memorizing a few photos.

**Poly Haven API terms (checked 2026-10-08):**
- Free for any purpose.
- Users must be told the assets came from Poly Haven.
- Requests need a unique User-Agent.

Downloads go to `data/backgrounds/`, which is not committed. A `manifest.json` there records each file's source, authors, and license.

## D7 — Synthetic train/dev splits (2026-10-08)

**Decision:** synthetic train and dev sets share nothing a model could memorize.
- Seeds come from ranges that can never overlap: train starts at 0, dev at 100,000,000.
- Background photos are split by a hash of the file name: about 20% are dev-only and the rest train-only. A photo keeps its split when new photos are added.
- Procedural backgrounds are fresh for every seed, so both splits use them.

**Why:** if dev scenes reused the training backgrounds, a model could separate gauge from background by memory. The dev score would then be optimistic, while real photos always show backgrounds the model never saw.

**What each set answers:**
- Synthetic dev: "did the model learn the synthetic task?"
- Real dev images: "does it transfer to real photos?"

## D8 — Same inputs for every design; A0 finds the scale ends itself (2026-10-09)

**Decision:** every design gets the same inputs: `min`, `max`, and `unit`. Each design finds the angles of the min and max marks on its own. A caller may still pass the angles, as an optional override for any design.

A0 finds the ends from the ticks:
- Major ticks are ink runs that start at the tick ring and reach inward.
- The dead zone is the widest empty gap between neighboring ticks.
- If a second gap scores almost as high, the reading is `low_confidence`.

**Why:**
- If A0 got the angles while Design A had to find them, the comparison would not be fair.
- Assuming a standard 270° sweep would be a silent guess.

## D9 — A0 is frozen after one improvement (2026-10-09)

**Decision:** A0 gets one improvement, an affine tilt correction, and is then frozen. The correction fits an ellipse to the face and stretches it into a circle. The face is filled between Canny edges, which act as walls.

**Synthetic dev results (in-range needles, n = 914):**

| | within 2% FS | within 5% FS | `ok` but >5% off | abstained | off-scale status right |
|---|---|---|---|---|---|
| before | 21.2% | 27.7% | 8.6% | 47.9% | 37.2% |
| after | 34.0% | 53.7% | 10.0% | 24.3% | 62.8% |

**Known limitation:** under perspective, the dial's true center is not the center of its ellipse. With the camera at three dial-sizes' distance and a 20° tilt, the gap is already about 5% of the radius, even though the ellipse itself is fitted to within 0.1%. That gap is now A0's main error.

The full fix is projective rectification: given the ellipse and the true center, the vanishing line is the polar of the center with respect to the ellipse. It needs the center as an input. Design A predicts the center as a keypoint, so this rectification is built as shared geometry when Design A is built.

**Real dev results (2026-11-13, A0 unchanged):**

| Dev set | In-range needles | Within 2% FS | `ok` but >2% off | Abstained | Said off-scale |
|---|---|---|---|---|---|
| MeasureBench, 97 photos | 97 | 3.1% | 12.4% | 68.0% | 15.5% |
| Aalborg, 32 frames of 7 gauges | 25 | 12.0% | 4.0% | 0.0% | 80.0% |

- **Scale ends are the main failure.** A0 puts the scale ends at the widest gap in the tick ring. On real dials, glare, a shiny bezel or a cable across the face opens a wider gap, and A0 puts an end there. A needle in the right place then reads as off the scale. In the four Aalborg frames drawn for inspection, A0 found the dial and the needle every time.
- **Needles:** on 51 of the 97 MeasureBench photos, A0 stops at "two needle-like lines": counterweights, shadows and printed lines look like a second needle. These are explicit failures, not wrong numbers.
- **Stability** (every frame of the four Aalborg videos whose needle does not move):
  - On man5, 90% of the 451 frames read within 0.3% FS of each other.
  - On man4, A0 switches between two choices of scale end, so the readings spread over 10.9% FS while the needle stands still.
  - On man7, the needle sits below zero, but A0 reports `above_range` in 559 of 573 frames because it has the two ends swapped.

The scale ends, not the needle, decide most real errors. This supports predicting the min and max marks as keypoints in Design A, next to the center.

## D10 — Real images: sources and roles (2026-10-09)

**Decision:** no own photos. Every real image comes from a public source with a clear license, and each source has exactly one role.

| Role | Source | License |
|---|---|---|
| Test | Wikimedia Commons, categories Pressure gauges, Manometers, Vacuum gauges, Gauges | CC0, public domain, CC BY, CC BY-SA (per file) |
| Real dev | Aalborg pressure gauge data (Kaggle); MeasureBench dial images | Aalborg CC BY 4.0 (Kaggle's listing; first recorded here as CC BY-SA 4.0 by mistake); MeasureBench CC BY-SA 4.0 |
| Training (Design A) | Roboflow Universe datasets with keypoint labels | CC BY 4.0, verified per dataset before use |

**Contamination:** VLMs were trained on web images and may have seen these photos.
- The test uses photos whose readings were never published, so no model can recall an answer.
- Commons files that MeasureBench uses are excluded, because their readings are public.
- The README reports this as a limitation.

**Duplicates:** images are compared across sources by perceptual hash. If a duplicate appears in the test set and elsewhere, it stays in the test set and is removed from the other source.

**Protocol:**
- Test candidates are chosen by metadata only: category, license, format, and size.
- Eligibility and readings are labeled by the user, following `docs/labeling-guideline.md`.
- No evaluated reader or model looks at the test images before the labels and image hashes are committed. The assistant's role is set by D11.

## D11 — The assistant and the test images (2026-10-15)

**Decision:** the assistant may look at test candidates, both for rule questions and to review labels. The images stay in the test set.
- Labels are the author's. When the assistant disagrees with a reading, it asks the author to re-read the image instead of supplying a value, and the author decides.
- The author's intra-rater agreement (first pass vs. the 10% relabel) is computed before any review, so that number is untouched by the assistant.
- Images the assistant saw are logged in `data/raw/commons/shown_to_assistant.jsonl`.
- The test set's documentation describes the labeling process in one factual sentence, for example: "labeled by the author; an AI assistant, which is not one of the evaluated systems, was consulted on rule questions and reviewed the labels."

**Why:**
- The evaluated systems never see the test images, so their results stay pre-registered.
- The review catches rule mistakes early.
- The assistant reads gauges poorly, so readings stay with the author.

## D12 — Uneven scales stay in the test set (2026-10-17)

**Decision:** a dial whose numbers are evenly spaced except in one section, most often a shortened first section, is eligible. Its label is marked `uneven_scale`, and results are reported with and without these dials. Scales whose spacing changes along the whole sweep (logarithmic, square-root) stay out of scope.

**Why:**
- The pattern is common on ordinary gauges: in a check of the eligible dials among the first 53 candidates, 8 of the 15 whose marks could be counted had it, from cheap 0–11 bar regulator gauges to old brass ones.
- A user would not notice it, so to them these are normal gauges. Excluding them would make the test set easier than real use.
- A reader that spaces values evenly between min and max has a built-in error on these dials, about 1.5–2% FS near the low end on the ones measured. That is the kind of weakness the comparison should show, not hide.

**Unprinted start:** on a pressure gauge, an unprinted start mark is labeled 0 and marked both `inferred_end` and `uneven_scale`, even when counting back with even spacing lands above 0. A pressure scale starts at 0 unless another start number is printed. If that assumption is wrong for a dial, the error stays inside two subsets that are reported on their own.

**Rejected:** excluding dials whose shape error exceeds 1% FS. Measuring that from a photo needs the dial's true center, and on tilted photos a few pixels of center error move the result by about 1% FS. The decision would then depend on the measurement more than on the dial. Counting gaps does not have this problem.

## D13 — Several photos of the same gauge (2026-11-03)

**Decision:** photos that show the same physical gauge all stay in the test set. Each is labeled on its own, and the notes of each say `same gauge: <pages>`. Confidence intervals come from a bootstrap that resamples gauges, not photos.

**Why:**
- Different photos of one gauge differ in angle, light, and often the reading, so each is a real test case. Keeping only one would throw away data.
- But they are not independent: a design that fails on a gauge's face tends to fail on all of its photos. Counting them as independent would make the intervals look narrower than the evidence supports.
- Resampling whole gauges keeps every photo and still gives honest intervals. Sample sizes are reported in images and in gauges.

**Seen so far:** 6/7, 33/34, 93/94/95 and 183/184 among the eligible images of the first 200 candidates.

## D14 — MeasureBench dial gauges as real dev data (2026-11-10)

**Decision:** the 139 dial pressure and blood pressure gauges of MeasureBench's real-world split are the first real dev set. The AI assistant labels eligibility and the scale (`min`, `max`, `unit`) with the test-set guideline; the author checks a sample. Readings are MeasureBench's intervals.

**Why:**
- D11 keeps readings with the author because the test set must stay unbiased. Dev data only steers tuning; a small label error shifts a setting slightly and is caught by the next dev run, never reported as a result.
- MeasureBench gives readings but no scale range, and every design needs the range as input (D8). Labeling the range is the missing step.
- The same guideline keeps dev and test comparable: a design tuned on gauges the test set would exclude would be tuned for the wrong task.

**Overlap with the test set:** checked by a 256-bit difference hash (`evaluation/dedup.py`). A 64-bit hash flagged two different dials as copies, because round white dials look alike at 9x8 pixels; at 256 bits copies differ by 0-1 bits and the closest different dials by 68. No copies were found. Two other photos of a test-set gauge were dropped.

## D15 — Aalborg test videos as real dev data, read by the assistant (2026-11-11)

**Decision:** the seven test videos of the Aalborg data (`man1` … `man7`, cropped to the dial) are the second real dev set. The data holds no readings: its numbers are the paper's own needle angles. The AI assistant picks 32 frames and labels them in full with the test-set guideline, reading included; the author checks a sample. Every frame of the four videos whose needle does not move also serves a label-free stability check.

**Why:**
- D14 took readings from MeasureBench; here there are none to take. The paper's angles cannot stand in: a design would be scored against another reader, that reader's errors included.
- The assistant is not one of the evaluated designs (Design C uses Qwen and Gemini), so its readings give none of them an answer. The risk is plain label error, which the author's check and dev-only use (D14) contain.
- Seven videos are seven gauges, not 20,000 samples: frames of one video are near-copies (D13). Frames are picked for spread: in the three videos where the pressure changes, the steady part and the fall at the end, skipping frames with a smeared needle where a sharp one is near; in the four where it does not, the first and the last frame.
- In a video whose needle does not move, readings that differ between frames are error, whatever the true value. The check cannot see a reader that is off by the same amount in every frame; the labeled frames cover that.

**Overlap with the test set:** no frame is within 25 bits of a test candidate (closest: 71). The gauges sit in sewer pump stations in Aalborg and were filmed by the paper's authors.

## D16 — Real training data for Design A: two Roboflow datasets, strictly filtered (2026-11-16)

**Decision:** Design A's real training images are 563 images from two Roboflow Universe datasets, project-kaqwa's keypoints (version 1) and computer-vision-ygqpn's gauge reader (version 11). Both are CC BY 4.0 and unaugmented. Two kinds of image are left out: those whose license the uploader cannot grant, and those that show a dev-set gauge. `evaluation/train_roboflow/manifest.csv` lists every image with its decision.

**Why:**
- They label the four points Design A needs: needle pivot, needle tip, min mark and max mark. On real photos, A0 fails mostly at the scale ends (D9).
- Their image counts overstate their variety: of 1,235 images, 563 are kept, and these fall into 109 scenes. Synthetic data stays the main source; these images add real photographic conditions.
- Only unaugmented versions are used, for two reasons. Some exported augmentations mirror the image, which turns a clockwise scale counterclockwise (guideline rule 5). And copies of one photo would leak across a train/validation split.

**Left out:**
- 241 web catalog photos and screenshots. The uploader's CC BY 4.0 cannot cover them, and D10 asks for a clear license.
- 114 frames of watermarked stock footage.
- 317 images of dev-set gauges:
  - frames of the Aalborg test video man3;
  - phone photos of Aalborg's man1, man2, man4/man5 and man6 at their pump stations;
  - two videos of the TS gauge in MeasureBench's `pressure_gauge_0`.
  The evaluation source keeps these gauges, as the test set does with its own duplicates (D10).
- The ITU dial-meter dataset as a whole: it is two videos of that same TS gauge.

**Not pursued:** gauge-analog (9,139 images, MIT). It has no downloadable version, and it most likely gathers the same sources.

## D17 — Design A: three ways to find the points, compared on dev by rules fixed in advance (2026-11-17)

**Decision:** Design A finds four points on each dial: the needle pivot, the needle tip, the min mark and the max mark. `gaugelens.points` turns them into a reading. Three ways of finding the points are trained on Kaggle and compared on the dev sets, and the best becomes Design A. The rules below are fixed before any of the three is trained.

**The three ways:**
1. **Points as boxes.** One D-FINE detector finds the dial and each point as a small box. A point is the centre of its box.
2. **Detector, then crop.** The same detector's dial box is cut out and scaled to a fixed size. A heatmap model finds the four points in the crop.
3. **Keypoint R-CNN** (torchvision). One model finds the dial and its four points together.

**The same conditions for all three:**
- **Data:** synthetic training images plus the Roboflow images of D16. The Roboflow images are split by scene, 15% to validation. Synthetic validation images come from their own seed range. The test set never leaves the author's machine.
- **Training:** each model trains until its validation loss stops improving, with a cap of 3 hours on the same Kaggle GPU. The GPU time used is reported.
  - A fixed short budget would favour the model that learns fastest, not the one that ends up best.
  - Way 2 reuses way 1's detector for the dial box.
- **Reading:** one reading per image, from its highest-scoring dial. The points go through `read_points` with the known range (D1) and the provisional 1% FS edge margin. No dial, or points that define no scale, give `unreadable`.

**Decision rule:**
1. The primary measure is the share of in-range needles within 2% FS on MeasureBench, which with 97 photos is the most varied dev set.
2. A way wins outright if it leads each of the others by at least 5 percentage points. With 97 photos, one standard error of a share near one half is about 5 points.
3. Otherwise the ways within 5 points of the best are compared on their `ok` readings more than 2% FS off (confidently wrong) on MeasureBench. If those also lie within 2 points of each other, the faster ONNX model on CPU wins.
4. A way whose ONNX export does not run on CPU with ONNX Runtime cannot become the default (D3).

The following are reported but do not decide: the 32 Aalborg frames, the stability set, synthetic validation, and the pixel error of each point.

## D18 — Design A finds the points with way 2: detector, then heatmaps on the crop (2026-11-23)

**Decision:** Design A is way 2 of D17. D-FINE finds the dial, a heatmap model finds the four points in a crop of it, and `gaugelens.points` turns them into a reading. By D17's rule 2 it wins outright: on MeasureBench it leads way 1 by 11.3 points and way 3 by 22.6, where 5 were needed. Its two ONNX files run on CPU (rule 4).

**Primary measure:** MeasureBench, 97 photos, in-range needles within 2% FS.

| | Within 2% FS | `ok` but >2% off | Abstained | Median error |
|---|---|---|---|---|
| A0 (D9) | 3.1% | 12.4% | 68.0% | 15.7% |
| Way 1: points as boxes | 40.2% | 37.1% | 20.6% | 1.9% |
| **Way 2: detector, then heatmaps** | **51.5%** | 44.3% | 1.0% | 1.5% |
| Way 3: Keypoint R-CNN | 28.9% | 64.9% | 1.0% | 4.2% |

**Reported, not deciding:**

| | Way 1 | Way 2 | Way 3 |
|---|---|---|---|
| Aalborg, 25 in-range frames within 2% FS | 96.0% | 96.0% | 88.0% |
| Aalborg, 7 off-scale frames with the right status | 57.1% | 85.7% | 71.4% |
| Stability, man4 / man5: spread p5–p95 (max–min) | 0.2% (0.5%) / 0.7% (7.2%) | 0.4% (0.6%) / 0.7% (1.2%) | not run |
| Stability, man6 above range / man7 below range: right status | 24% / 67% | 100% / 64% | not run |
| Validation, real dials: median point error (share of radius), centre / tip / min / max | 1.3 / 2.5 / 1.3 / 1.0% | 0.8 / 1.2 / 1.6 / 1.1% | 1.5 / 1.9 / 1.6 / 1.6% |
| CPU latency, one thread, Apple M3 | 320 ms | 398 ms | 4,068 ms |
| Training on a Kaggle T4 | 180 min, cap reached | 153 min, stopped improving | 181 min, cap reached |

- Way 3 was not run on the stability set: at about 13 s per frame with eight processes, its 3,186 frames would take more than an hour, and it had already lost on the primary measure.
- Way 2's validation errors come from crops cut at the labeled box, so they are its upper bound. On the dev sets, its crops come from way 1's detector.
- Ways 1 and 3 hit the 3-hour cap while still improving slightly. D17 set that cap, and the result stands.

**Provenance:** code at commit `3f43f8b`, torch 2.11.0+cu130 on Kaggle. The detector starts from `ustc-community/dfine-small-coco` at Hugging Face commit `f79e65b5`. The ONNX files stay out of the repository (`models/design_a/`).

**Open weaknesses:** these are the next work, tuned on dev only.
- **Confidently wrong:** 44.3% of MeasureBench readings are `ok` but more than 2% FS off. Way 2 has no `low_confidence` yet. Its heatmap peaks and detector scores are the candidates for one.
- **Weak subsets:** gauges with an inferred end reach 25.6%, blood pressure gauges 23.5%.
- **Edge margin (D4):** man7's needle rests about 0.8% FS below zero. The guideline calls that `below_range`; the provisional 1% FS margin reads it as 0. This is the open edge-margin item, now with a reader to choose it on.

## D19 — Design A, round 2: unprinted starts, turned scales, any orientation (2026-12-02)

**Decision:**
- The synthetic generator reaches revision 2. 30% of dials print no number at the min mark: a blank, a box as on blood pressure gauges, or a dot. 15% of dials turn the whole scale within the face by up to 90°, with the numbers upright.
- Half of the heatmap model's training crops are now turned by any angle, the other half by up to 30° as before.
- Only the heatmap model is trained again; the detector (D18) stays.

**Why:** the 43 MeasureBench readings that way 2 gave as `ok` but more than 2% FS off (D18) were drawn and sorted by cause:

| Cause | About |
|---|---|
| Unprinted start: the min mark is put on the first printed number | 20 |
| Photo turned or upside down, or a scale that starts elsewhere | 4 |
| Needle tip and tail confused | 5 |
| Two scales mixed | 6 |
| Unfamiliar design, or a different object taken for the dial | 3 |
| Other: perspective, small offsets | 5 |

- **The training data taught this.** The generator put a number on every major tick and kept every scale symmetric about 6 o'clock. Its dials turned by about 25° at most, and the crops by 30° more. The model learned that the min mark is the first number at the lower left. Every blood pressure gauge reads 15–20 mmHg low, because the model puts 0 on the printed 20 instead of the box.
- **A confidence threshold could not catch these.** The model is sure of itself, because the tick it points at is really there.
- **The guideline already expects this.** It counts unprinted starts as common (D12).

**How:**
- The new choices come from their own random stream (`variety_rng`). A seed without them draws exactly the scene it drew before. This was checked on 30 such seeds of the synthetic dev set: same labels, same JPEG bytes.
- `dataset.json` records the generator revision.

**Measure:** as in D18. That is MeasureBench within 2% FS, the share of `ok` readings more than 2% FS off, and the subset with an inferred end; the round-1 model is the reference. The dev set was used to find the causes. The changes target kinds of dial, not the 97 photos.

**Outcome (2026-12-07): worse on every measure; the round-1 model stays Design A.**

| MeasureBench, within 2% FS | Round 1 (D18) | Round 2 |
|---|---|---|
| All 97 | **51.5%** | 47.4% |
| Inferred end | **25.6%** | 15.4% |
| Blood pressure gauges | **23.5%** | 11.8% |
| Pressure gauges | **57.5%** | 55.0% |
| In-range needles called off-scale | **3.1%** | 9.3% |
| `ok` but >2% FS off | 44.3% | 42.3% |

The 25 Aalborg frames read 96.0% within 2% FS both times. Round 2 trained for 180 minutes and stopped at the cap; round 1 had stopped improving at 153 minutes.

- **The ends left the bottom of the dial.** On upright photos, round 2 often put the min or max mark on a number in the middle of the scale, for example on 120 and 210 of a blood pressure gauge. That gave new gross errors on photos round 1 had read within 1% FS.
  - Most real photos show an upright dial with its ends at the bottom.
  - Crops turned by any angle and scales turned within the face took that cue away.
  - Nothing replaced it: the model did not learn to find the ends by reading the numbers.
- **The blood pressure offset stayed.** The model still puts 0 on the printed 20. The synthetic box replaced the number but kept the tick. A real gauge has the box and no tick there, so the synthetic dial did not match what it was meant to imitate.
- **Three changes were made at once.** A few tyre gauges read better, for example `pressure_gauge_83` from 8.5% to 1.2% FS off, but which change helped cannot be told apart.

**What changed in the code:**
- The variety of revision 2 is optional and off by default (`--variety`, `DatasetConfig.variety`). Without it, every seed draws what revision 1 drew; this was checked on 60 synthetic dev seeds, labels and JPEG bytes.
- Training crops turn by up to 30° again.

A later round should change one thing at a time and judge it on the same measures. Each round also spends the small dev set again (D14), so their number should stay small.

## D20 — Design A says `low_confidence` when a heatmap peak is weak (2026-12-07)

**Decision:** Way 2 reports `low_confidence` instead of `ok` when the weakest of its four heatmap peaks is below 0.54; the value is still given. A peak is the model's own certainty about a point; the target peak in training is 1.

**How it was chosen:** these rules were written down before any threshold was computed.
- **Candidates:** the detector's dial score; the heatmap peaks (the weakest, and each point's own); and four geometric checks. The checks were the scale's sweep, the ratio of the two marks' distances from the pivot, the tip's distance against the marks', and the pivot's offset from the box centre.
- **Selection:** the threshold that flags the most MeasureBench readings more than 2% FS off, while flagging at most 10% of the right ones.
- **Check:** the chosen rule must also flag at most 10% of the right readings on synthetic dev and on Aalborg.
- **Size:** at most two signals, since MeasureBench gives only 43 wrong and 50 right `ok` readings.

| Rule (best threshold) | Wrong flagged, MeasureBench | Right flagged, MeasureBench | Right flagged, synthetic dev | Right flagged, Aalborg |
|---|---|---|---|---|
| Min mark's peak < 0.62 | 13 of 43 | 10% | 0% | 0% |
| **Weakest peak < 0.54** | **18 of 43** | **8%** | **0%** | **0%** |
| Sweep more than 20° from 270° | 25 of 43 | 10% | 40% | 0% |

The sweep rule fails the check. It mostly asks whether a dial is a blood pressure gauge, since those sweep about 310° and most of them read wrong (D19). It would also flag every right reading on a 240° or 300° scale. The other geometric checks separated right from wrong barely better than chance (AUC 0.45–0.54 on MeasureBench).

**Effect:**
- On MeasureBench, `ok` readings more than 2% FS off fall from 44.3% to 25.8%; for pressure gauges, from 38.8% to 18.8%.
- 4 of the 50 right readings become `low_confidence`.
- Within 2% FS stays 51.5%, because a `low_confidence` reading keeps its value.
- No reading becomes `low_confidence` among the Aalborg frames, the 914 in-range synthetic dev dials, or the 3,186 still-needle frames.

**Limits:**
- Systematic errors stay `ok`. On blood pressure gauges the model is sure of the wrong tick, so its peaks are high.
- The threshold was chosen from three rules on 93 readings. The test set will show how it holds.

## D21 — The edge margin stays 1% FS (2026-12-07)

**Decision:** a needle up to 1% FS beyond an end mark reads as that end mark; beyond that, it is `below_range` or `above_range` (D4). This settles the protocol's open item on the edge margin.

**How it was chosen:** these rules were written down before the counts.
- **Candidates:** 0%, 0.5%, 1%, 1.5%, 2% and 3% FS.
- **Measure:** status errors with Design A (D18). An error is an in-range needle called off-scale, or an off-scale needle called in range or put on the wrong side.
- **Sets:** MeasureBench (96 readable), the 32 labeled Aalborg frames, and synthetic dev (1,000).
- **Choice:** the fewest errors wins; on a tie, the provisional 1% stays.
- **Not counted:** the 3,186 still-needle frames. They are four gauges, so their frames would outvote everything else (D13); they are reported only.
- **No retraining:** each margin was applied to the points Design A had already found.

| Margin | MeasureBench: in range called off-scale | Aalborg: false / missed | Synthetic: false / missed | Errors |
|---|---|---|---|---|
| 0% | 5 | 1 / 0 | 5 / 0 | 11 |
| 0.5% | 5 | 1 / 0 | 0 / 0 | 6 |
| **1%** | **3** | **1 / 1** | **0 / 0** | **5** |
| 1.5% | 3 | 1 / 2 | 0 / 0 | 6 |
| 2% | 2 | 1 / 2 | 0 / 2 | 7 |
| 3% | 1 | 0 / 4 | 0 / 12 | 17 |

- **A smaller margin** turns needles resting on zero into `below_range`, because the reader's angle is a little off.
- **A larger margin** misses needles that are really past an end.
- **The difference is small.** Between 0.5% and 1% it is one reading, which is why the rule had to be fixed in advance.
- **Still-needle frames (reported only):** man4, man5 and man6 keep the right status at every margin up to 2%. man7's needle rests about 0.8% FS below zero, a label marked `sure: no` (D15). It gets `below_range` in all its frames at 0.5%, in 64% of them at 1%, and in 30.5% at 1.5%.

The guideline labels a needle off-scale once it is past the mark by more than its own width (labeling guideline, section 4). The 1% margin lets the reader's error absorb about the same distance.

## D22 — Design B: foundation models without training read real dials poorly (2026-12-07)

**Decision:** Design B is `gaugelens.foundation`, as it stands now; it is not tuned further.
- Grounding DINO tiny finds the dial from the text "a pressure gauge".
- SAM 2.1 small outlines the face, and the face's ellipse is stretched into a circle.
- SAM 2.1, prompted on two rings of points around the centre, outlines the needle. The needle is the long, thin candidate that passes the centre; its tip is its far end along its axis.
- The scale ends border the widest empty arc of the tick ring. The ring's radius is found per dial, as the radius where print alternates most often with the face.
- Both models are Apache-2.0, through the `foundation` extra.

**How it was built:**
- The thresholds were set from the parts' geometry before any run: dial score 0.3, needle reach and thinness, gap length 30–200°, and a second gap at 0.7 of the widest making the ends unsure.
- Two design faults were found on 8 MeasureBench photos and fixed:
  - the largest SAM mask was the whole gauge with its bezel, not the face;
  - a single prompt at the centre outlined the hub, not the needle.
- The tick ring's radius and the needle's thinness were then developed on synthetic scenes only.
- After that, MeasureBench and Aalborg were each read once.

**Results:**

| | Within 2% FS | `ok` but >2% FS off | Abstained |
|---|---|---|---|
| Synthetic dev, 36 in-range of 40 | 58.3% | 19.4% | 22.2% |
| MeasureBench, 97 | 3.1% | 22.7% | 60.8% |
| Aalborg, 25 in-range frames | 16.0% | 4.0% | 68.0% |

For comparison, Design A reads 51.5% of MeasureBench and 96.0% of the Aalborg frames within 2% FS (D18, D20); A0 reads 3.1% of MeasureBench.

**Why so far below Design A:**
- **The scale ends.** On MeasureBench, B gives up on 55 photos because it finds no plausible gap, or more than one. Numbers, glare, logos and second scales break the tick ring of real dials. A0 fell at the same step (D9); B inherits its idea, with better masks underneath.
- **What foundation models already do:** they find the dial and the needle well.
- **What needs training:** knowing where a scale starts and ends, which is what Design A's heatmaps learned.

**Cost:** about 7.5 s per image on one CPU process (Apple M3), against 0.4 s for Design A. Most of it goes to Grounding DINO and to SAM's 72 needle prompts.

**Not run:** the 3,186 still-needle frames, which would take hours at this speed.

## D23 — Design C: a vision-language model reads the gauge (2026-12-08, results 2026-12-09)

**Decision:** Design C is `gaugelens.vlm`. A vision-language model (VLM) gets the photo and a question, and answers in JSON.
- **Main candidate: Qwen3.5-9B** (`Qwen/Qwen3.5-9B` at commit c202236, Apache-2.0). It is open, so it could ship with the library. It needs a GPU: about 19 GB in float16, run on Kaggle's two T4s (`notebooks/design_c_kaggle.ipynb`).
- **Reference: Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`), free tier**, run on the author's machine with the author's own key. It is closed, so the library cannot ship it; it only shows how far a closed VLM gets.
- **Why Flash-Lite:**
  - The `gemini-flash-latest` alias was refused as overloaded (HTTP 503).
  - `gemini-3.6-flash` answered, but its free tier allows 20 requests a day, and a run needs about 260. It also took up to a minute per photo.
  - Flash-Lite's free tier allows 500 a day and 15 a minute.
  - A fixed version also keeps the same model across runs.
- The free tier may use what it is sent to improve Google's products. So it gets public dev photos only (MeasureBench and Aalborg): never the test set, never our labels. The key goes in a header, never in a URL.
- No other paid or closed API is used (project rule).

**The question** (`vlm.question`):
- It gives the scale's range and unit, as the v0.1 API does (D1), and asks for the needle's value.
- It asks for `below_range` / `above_range` past the scale's ends, and `unreadable` when the model cannot read.
- The answer must be JSON only: `{"status": ..., "value": ...}`.
- Qwen runs greedy, without its thinking mode, with at most 96 new tokens.
- Gemini gets a JSON response type and otherwise its defaults. Flash-Lite thinks only minimally by default. No temperature is sent, because versions from 3.6 on ignore it, so its answers are not deterministic.
- The run records which model version answered. Every answer is saved as it arrives, so a run stopped by a limit or a dropped connection resumes.
- Photos are shrunk to at most 1024 px on the long side.

**Turning the answer into a reading** (`vlm.parse`), the same rules for both models:
- No JSON, an unknown status, or `ok` without a number → `unreadable`.
- A status other than `ok` is kept, with the note "as the model said".
- A value past an end by more than the edge margin (1% FS, D21) → `below_range` / `above_range`. Within the margin, it is clamped to the end.
- The model has no heatmap peaks, so Design C never says `low_confidence`.

**Also run, for information only:** `c_auto` and `gemini_auto` ask without the range. The model reads the scale's ends and unit too. This is how MeasureBench scores VLMs; v0.1 does not offer it.

**What to expect:**
- MeasureBench's paper reports the best VLM, Gemini 2.5 Pro, at about 31.5% on real dials, and Qwen3-VL-8B at about 15%. Those runs did not give the range.
- MeasureBench is public, so a VLM may have seen its photos in training. A high score there may overstate it. Aalborg's frames are less likely to have been seen.

**Results** (2026-12-09): the same `run_dev` metrics as A, A0 and B, on MeasureBench (97 photos) and the labeled Aalborg frames (25 in range, 7 with the needle off the scale). The Qwen runs were made on Kaggle and scored on the author's machine with `run_dev --saved`.

| | MeasureBench: within 2% FS | MeasureBench: `ok` but >2% FS off | Aalborg: within 2% FS | Aalborg off-scale: status right | Time per photo |
|---|---|---|---|---|---|
| A (D18, D20) | 51.5% | 25.8% | 96.0% | 6 of 7 | 0.4 s, one CPU thread |
| C: Qwen3.5-9B | 35.1% | 62.9% | 28.0% | 0 of 7 | 3.3 s, two T4 GPUs |
| C: Qwen3.5-9B, no range | 34.0% | 64.9% | 32.0% | 0 of 7 | 5.6 s, two T4 GPUs |
| Gemini 3.5 Flash-Lite (reference) | 45.4% | 53.6% | 20.0% | 0 of 7 | 1.6 s, web API |
| Gemini, no range | 40.2% | 57.7% | 16.0% | 1 of 7 | 1.4 s, web API |
| B (D22) | 3.1% | 22.7% | 16.0% | 1 of 7 | 7.5 s, one CPU process |

**What the results show:**
- **The VLMs never hold back.**
  - In 258 answers each (both modes), Qwen never said `unreadable`. Gemini said it once, without the range, when its own scale ends came out reversed.
  - So every wrong reading is a confident one: 54–80% of the in-range photos, against A's 26% on MeasureBench and 0% on Aalborg.
- **They read coarsely.**
  - About 60% of their readings are within 5% FS, but far fewer are within 2%.
  - A typical miss is about one minor tick. On Aalborg gauge man2, the truth is 0.3 bar and Qwen reads −0.2.
- **They miss an off-scale needle.** A needle resting on the stop pin below zero is read as 0 or a little above it.
- **The range barely helps** (Qwen 35.1% against 34.0%, Gemini 45.4% against 40.2%). The models find the scale's ends themselves. Their trouble is placing the needle precisely.
- **MeasureBench against Aalborg:**
  - Both VLMs read MeasureBench better than Aalborg: Gemini 45% against 20%, Qwen 35% against 28%. A does the opposite.
  - MeasureBench is public and may be in their training data. Aalborg's video frames are also smaller and less sharp.
  - These sets cannot tell the two causes apart.
- **Comparison with the paper:** the paper scored Qwen3-VL-8B at about 15% without the range. Qwen3.5-9B scores 34% here without the range. The model is newer, and the paper scores a reading differently, so the two numbers are not directly comparable.

**Outcome:** on the dev sets, Design A leads on every measure v0.1 cares about:
- accuracy;
- honesty (confidently wrong);
- the off-scale status;
- cost.

Design C stays in the comparison as a baseline. Gemini is never run on the test set (above). Qwen on the test set needs a GPU on the author's machine, or a smaller form of the model, because the test set never leaves that machine (D17). This is settled together with the release gate (D24).

## D24 — The release gate; Qwen reads the test set on Kaggle (2026-12-09)

**The default design is A:** way 2 (D18), with `low_confidence` (D20) and the 1% FS edge margin (D21).
- It was chosen on the dev sets (D18, D23). The test run measures it; it does not choose it.
- Every design still runs once on the test set and is reported in the same table.
- **Why:** choosing the best of several designs by their test scores would inflate the winner's score by chance. That is tuning on the test set in a quieter form.

**The gate:** v0.1 is released without the "experimental" label only if A meets all three conditions on the test set's 137 `value` images.

| Condition | Measure | Threshold |
|---|---|---|
| Better than A0 | A's accuracy at 2% FS minus A0's, on the same images | 95% gauge-bootstrap interval above zero |
| Useful | Accuracy at 2% FS | at least 60% |
| Honest | Confidently wrong (`ok`, more than 2% FS off) | at most 10% |

- The measured shares decide; their intervals are reported next to them.
- The 9 off-scale images and the 3 `unreadable` ones are too few to gate on; they are reported.
- **If A fails**, v0.1 is still released, marked experimental in the README, with the test results as they came out.

**Why these thresholds:**
- They come from what a user needs, not from what A reached on the dev sets: most readings right, and a confident wrong answer at most one time in ten.
- **Expected outcome:** the test photos come from Wikimedia Commons and look most like MeasureBench. There A read 51.5% within 2% FS and was confidently wrong on 25.8% (D20), so A will probably fail the gate.
- Lowering the bar until A passes would be tuning on the test set in another form.

**Qwen on the test set:** Design C needs a GPU, and the author's machine (8 GB of memory) cannot hold Qwen3.5-9B. So it runs on Kaggle, under these rules:
- **Why this does not break D17's rule:** D17 kept the test set off Kaggle so that it could never enter training. A model with fixed weights trains on nothing, so this decision narrows the rule: no test image is ever used to train or tune anything, and a fixed model may read the test images on Kaggle.
- **Where the images come from:** the notebook downloads them itself, from the Commons URLs in `sources.csv`, and checks each file's SHA-256. Nothing is uploaded from the author's machine.
- **What the notebook reads and writes:** it reads only the inputs every design gets (the image, `min`, `max` and `unit`, D8), never the readings. It writes predictions only.
- **Scoring:** the predictions are scored on the author's machine, together with the other designs.
- **Once only:** it runs at the commit that freezes the protocol, with no smoke run on test images.
- Gemini is not run on the test set (D23).
- **Amended on 2026-12-10:** Commons re-rendered 3 of the thumbnails that were labeled, so the notebook reads the labeled files from the author's private Kaggle dataset instead (protocol, Amendment 1).

**Changes after the test run:**
- Until the test run, the gate may still change, recorded as a decision.
- After it, the v0.1 gate and its outcome stand.
- A later change of mind applies to the next model release, which gets a fresh test set (D2).

## D25 — Test set v1: A is the best design but misses the gate, so v0.1 is experimental (2026-12-11)

**The run** followed the frozen protocol (2026-12-09) and its Amendment 1.
- **Where:**
  - A0, A and B ran on the author's machine, on CPU (Apple M3, 8 GB).
  - C and C without the range ran on two Kaggle T4 GPUs.
- **How often:** each design ran once.
  - B was started twice. The first start stopped at model loading, because `torchvision` was missing, before any image was read. The second start ran unchanged.
  - An earlier Kaggle attempt for C stopped before reading any image (Amendment 1).
- **Records:** predictions, run logs and the report are in `evaluation/test_set_v1/results/`.

**Results** on the 137 `value` images (130 gauges). The brackets are 95% intervals from the bootstrap over gauges.

| Design | Within 2% FS | Confidently wrong | Flagged wrong | Abstained | Median error | Time per image |
|---|---|---|---|---|---|---|
| A0 | 0.7% [0.0, 2.2] | 9.5% [5.0, 14.7] | 1.5% | 63.5% | 43.0% FS | 0.19 s (p90 4.3 s), CPU |
| **A** | **52.6% [44.1, 60.9]** | **9.5% [5.1, 14.7]** | 21.2% | 2.2% | **1.1% FS** | 0.39 s, CPU |
| B | 6.6% [2.9, 10.9] | 23.4% [16.5, 30.5] | 10.2% | 58.4% | 21.2% FS | 9.5 s, CPU |
| C, Qwen3.5-9B | 12.4% [7.3, 18.1] | 84.7% [78.5, 90.4] | 0.0% | 0.0% | 13.8% FS | 3.7 s, two T4 GPUs |
| C without the range | 10.9% [5.8, 16.8] | 88.3% [82.4, 93.4] | 0.0% | 0.0% | 17.3% FS | 5.9 s, two T4 GPUs |

The median error is over the images each design answered with a number.

**Off the scale and unreadable** (few images, so read these as examples):

| | A0 | A | B | C | C without the range |
|---|---|---|---|---|---|
| 9 off-scale needles: right status | 1 | 4 | 2 | 0 | 1 |
| 9 off-scale needles: given as `ok` | 1 | 0 | 2 | 9 | 8 |
| 3 unreadable images: given as `ok` | 0 | 1 | 1 | 3 | 3 |

**A on the protocol's subsets:**

| Subset | Within 2% FS | Confidently wrong |
|---|---|---|
| `sure: yes` (63) | 46.0% | 9.5% |
| `inferred_end` (28) | 39.3% | 7.1% |
| Without `uneven_scale` (74) | 56.8% | 2.7% |

**The release gate (D24):**

| Condition | Result | Verdict |
|---|---|---|
| Better than A0 | +51.8 points [+43.2, +60.3] | pass |
| Useful: at least 60% within 2% FS | 52.6% | **fail** |
| Honest: at most 10% confidently wrong | 9.5% | pass |

The honest condition passed on the measured share, as the gate prescribes. Its interval, 5.1–14.7%, still reaches above 10%.

**Outcome:** v0.1 is released marked **experimental**, with Design A as its reader and these results in the README.

**Compared with the dev sets:**
- **A matched its dev estimate.** It read 52.6% within 2% FS here and 51.5% on MeasureBench (D18).
  - It was confidently wrong far less often (9.5% against 25.8%). Most of its wrong readings carried `low_confidence` (D20): 21.2% of the images were flagged wrong.
- **C fell far below its dev results:** 12.4% here, against 35.1% on MeasureBench (D23).
  - It still never abstained, and it gave a number for all 9 off-scale needles.
  - **Two possible causes:** MeasureBench is public and may be in Qwen's training data (the caveat in D23), or these photos are harder for it. The run cannot tell the two apart.
- **B stayed far behind.** It gave up on 58% of the images and was confidently wrong on 23%.

**Looked at after the run, not pre-registered:**
- **Many gauges were photographed at rest.** In 69 of the 137 `value` images, the needle points at the scale's minimum.
  - On these, A reads 29 within 2% FS and says `below_range` or `above_range` for 19 of them. It reads 43 of the other 68 within 2% FS.
  - C reads 5 of the 69 resting needles and 12 of the other 68 within 2% FS.
- **What it suggests for the next version:** a needle at rest on its stop pin is A's main weakness. Telling "at the minimum mark" from "below it" is the first thing to improve.
  - Any such change gets measured on a fresh test set (D2), not on this one.

## D26 — v0.2 targets needles at rest; test set v1 becomes its dev set (2026-12-11)

**Decision:**
- **Scope:** v0.2 improves one thing, Design A on needles at rest. That means telling a needle on the min mark (status `value`) from one resting on the stop pin below it (`below_range`), and reading the min mark that the needle hides.
- **Dev data:** test set v1 becomes v0.2's real dev set (`python -m evaluation.run_dev commons-v1`). MeasureBench and Aalborg stay dev sets as before.
- **Test data:** v0.2 is measured on a fresh test set v2 (D2): new photos, the same labeling guideline, labels committed before any system reads them, run once.

**Why:** no dev or training data had shown the case that the test set was full of.

| Data | Needles at rest |
|---|---|
| Test set v1, 149 eligible photos | 69 on the min mark (of 137 `value`), 8 `below_range` |
| MeasureBench, 97 photos (the primary dev set) | 0 |
| Aalborg, 32 frames | 1 on the min mark, 5 `below_range` |
| Synthetic generator (revision 2) | none on the min mark. Values below the min fall 2–15% FS under it, and none rests on the drawn stop pin. |

- **The gap explains D25.** On the dev sets, A could not show this weakness, and its MeasureBench score (51.5%) still matched the test (52.6%).
- **No other labeled source exists.** Test set v1 is the only labeled real data with many needles at rest. A new dev set from Commons would double the labeling and use up the photos that test set v2 needs.

**What changes for test set v1:**
- **Its D25 results stay the record for v0.1.** Nothing in them changes.
- **It stops being a regression set.** From now on it is tuned on, so its numbers are dev numbers and never a headline. This replaces D2's "seen regression set" role for v1.
- **The view log ends.** The assistant may now look at its images while analysing errors, without logging (D11 ends for v1). The labels remain the author's, and the assistant still supplies no readings.
- **The labels stay frozen.** A doubt about a label found during development is recorded, not applied.

**Next:** the generator's changes and the rules for comparing v0.2 candidates on dev are fixed before any training (D27).
