# Virtual Try-On Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the data, training, and evaluation scripts needed for Runs 0–2 of the approved experiment plan.

**Architecture:** New `*_vton` scripts sit beside the old ones, so old experiments stay reproducible. One preparation script turns `mahalli-v1` into a Musubi dataset with real pairs and outfit swaps. One trainer extends the existing `PreviewTrainer`. Rendering and scoring are separate, resumable scripts.

**Tech Stack:** Windows, Python 3.12, PyTorch 2.11 cu128, Musubi Tuner v0.3.6, PowerShell 5.1, `unittest` (pytest is not installed).

**Spec:** `EXPERIMENT_PLAN.md`

## Global Constraints

- Data: `D:\Milad\TryOnData\mahalli-v1` as it is now: 124 train, 22 test, 6 extras. New data comes later.
- No person or garment in both training and test. Extras are never used.
- Prompts contain garment features and fixed sentences only. No description of the person.
- Image size 768×1024. Close-up 256×256 or 512×512.
- Learning rate `1e-4` to `1e-5`, `cosine_with_min_lr`, 100 warm-up steps, 2,000 steps, batch 1, rank 16, alpha 16, seed 42.
- Save and preview every 200 steps, 5 fixed pairs: `045-072-030`, `056-055-040`, `076-021-050`, `082-077-039`, `145-103-089`.
- Final model: average of steps 1,600, 1,800, and 2,000 (step 2,000 alone if S2 fails).
- Do not edit old scripts, old prepared folders, `runs/`, or `metadatav0.json`.
- Run 3 (decoded face loss) is a separate later plan, because it may be skipped.

## Review Focus

1. **A swap overwrites a real pair's cache.** Musubi names caches by target filename. Expected: every item has its own name. (Task 2)
2. **A caption is edited but the old text cache is reused.** Expected: training stops with a clear message. (Task 2)
3. **No face is found** in a person photo, target, or output. Expected: training data is reported by name; an output counts as a failure, never skipped. (Tasks 2, 4)
4. **A mix of `.png` and `.jpg`, rotated, or transparent photos.** Expected: read correctly, same framing as before. (Task 2)
5. **A render or run is interrupted.** Expected: rendering continues where it stopped; training never overwrites an existing run folder. (Tasks 3, 5)

## Files

| File | Responsibility |
|---|---|
| `scripts/vton_prompts.py` | Turn labels into a prompt; write `metadatav1.json` |
| `scripts/face_tools.py` | Find faces, make close-ups, aligned face chips, latent face map |
| `scripts/prepare_vton.py` | Build the prepared dataset and swaps |
| `scripts/train_vton.py`, `scripts/train_vton.ps1` | Trainer and launcher |
| `configs/klein-4b-r16-v2.toml` | New settings |
| `scripts/render_vton.py` | Render test images, base or distilled |
| `scripts/eval_vton.py`, `scripts/sheet_vton.py` | Scores and blind comparison sheets |
| `scripts/average_lora.py` | Average checkpoints |
| `tests/test_*.py` | One test file per script |

All tests run with `.venv\Scripts\python.exe -m unittest discover -s tests -v`.

---

### Task 1: Labels and prompts

**Files:** Create `scripts/vton_prompts.py`, `tests/test_vton_prompts.py`. Modify `mahalli-v1/garments.json` (add fields). Create `mahalli-v1/metadatav1.json`.

**Interfaces:**
- Produces: `build_prompt(garment: dict, headwear_case: str, closeup: bool = False) -> str`, with `headwear_case` in `"photo" | "matching" | "own"`; `metadatav1.json` rows `{target, person, garment, headwear_case, prompt}`.
- `garments.json` gains `headwear: bool`, `wrap: "none"|"head"|"shoulder"`, `length: "full"|"short"`, `pants: bool`.

- [ ] **Step 1: Write failing tests** with these exact outputs:

```python
F = dict(gender="female", puffy=False, headwear=True, wrap="none", length="full", pants=False)
M = dict(F, gender="male")
END = " Keep her arms, chest, and legs modestly covered. Keep her face, pose, and background."
eq(build_prompt(F, "photo"), "Dress the woman in image 1 in the outfit and headwear from image 2." + END)
eq(build_prompt(dict(F, headwear=False), "matching"), "Dress the woman in image 1 in the outfit from image 2 with a matching headscarf." + END)
eq(build_prompt(F, "own"), "Dress the woman in image 1 in the outfit from image 2. Keep her arms, chest, and legs modestly covered. Keep her headwear, face, pose, and background.")
eq(build_prompt(dict(F, puffy=True, wrap="head", pants=True, length="short"), "photo"),
   "Dress the woman in image 1 in the outfit, pants, and headwear from image 2. Make the skirt slightly puffy. Drape the shawl over her head." + END)
eq(build_prompt(dict(F, headwear=False, length="short"), "matching"),
   "Dress the woman in image 1 in the outfit from image 2 with a matching headscarf. Keep the dress short, with pants below." + END)
eq(build_prompt(M, "photo"), "Dress the man in image 1 in the outfit and headwear from image 2. Keep his face, pose, and background.")
eq(build_prompt(dict(M, headwear=False), "own"), "Dress the man in image 1 in the outfit from image 2. Keep his hair, face, pose, and background.")
self.assertTrue(build_prompt(F, "photo", closeup=True).endswith(" Image 3 is a close-up of her face."))
with self.assertRaises(ValueError): build_prompt(dict(F, headwear=False), "photo")
```

- [ ] **Step 2: Run them.** Expected: FAIL, module not found.
- [ ] **Step 3: Implement `build_prompt`.** Sentence order: outfit, puffy, wrap, short, modesty, keep, close-up.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Draft labels from the images** for the garments used in the 152 pairs, plus each pair's `headwear_case`. Write them to `label-review.csv` with a contact sheet.
- [ ] **Step 6: The user checks the labels.** Do not continue to Step 7 without this.
- [ ] **Step 7: Write the fields and `metadatav1.json`** with a `--write` option. It refuses to run if any used garment lacks a label. Expected: 152 rows, `metadatav0.json` unchanged.
- [ ] **Step 8: Commit** the script and tests.

### Task 2: Prepared dataset with swaps and close-ups

**Files:** Create `scripts/face_tools.py`, `scripts/prepare_vton.py`, `tests/test_face_tools.py`, `tests/test_prepare_vton.py`.

**Interfaces:**
- Consumes: `metadatav1.json`, `split.json`, `build_prompt`; `prepare_image` from `prepare_data.py`; YuNet from `prepare_face_crops.py`.
- Produces in `face_tools.py`: `find_face(rgb: np.ndarray) -> np.ndarray | None` (15 YuNet values); `closeup(photo: Image, size: int) -> Image | None`; `inner_chip(rgb, face, size: int) -> np.ndarray`; `latent_face_map(face, width=768, height=1024, weight=5.0) -> torch.Tensor` shaped `[64, 48]`.
- Produces in `prepare_vton.py`: `make_swaps(rows: list[dict], train_targets: set[str]) -> list[dict]`; folder `data/prepared-v1-{none|256|512}/` with `images/`, `real.jsonl`, `swaps.jsonl`, `train.toml`, `test-index.csv`, `faces.json`, `captions.json`.

- [ ] **Step 1: Write failing tests:**
  - `latent_face_map` has mean `1.0` (±1e-4), its largest value is at the face centre, and `weight=1.0` gives all ones.
  - `closeup` returns exactly `size × size`, and `None` for a blank image.
  - `make_swaps` on persons A (3 train targets) and B (1): returns 6 rows, all for A; none uses a test or extras target; none has a target with case `own`; each has `item` equal to `"swap-<input id>-to-<target id>"`; all `item` names are unique.
  - A caption changed after `captions.json` was written makes `check_captions(folder)` raise `ValueError` naming the pair.
  - A `.jpg` with EXIF rotation and a transparent `.png` both come out 768×1024.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Decisions:
  - Each swap's target is a **copy with the swap's own filename**, so its cache cannot collide.
  - A swap's input is the prepared target image; its close-up is cropped from the person's **real photo**.
  - Close-up: square, 1.2 × the distance from eyebrows to chin, from the full-resolution photo.
  - `train.toml` has two dataset blocks. Real pairs get `num_repeats = round(4 * swaps / real)`, so swaps are about 20% of steps. Swaps get 1.
  - Limit each person to 12 swaps, chosen with seed 42.
  - The close-up is `control_path_2`. With `none`, that key is absent.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Build `none`, `256`, and `512`.** Expected report: 124 real pairs, 22 test pairs, swap share 18–22%, and a list of missed faces (expected to be empty). Look at a sheet of 12 close-ups to confirm the scarf is mostly outside.
- [ ] **Step 6: Commit.**

### Task 3: Rendering and averaging

**Files:** Create `scripts/render_vton.py`, `scripts/average_lora.py`, `tests/test_average_lora.py`.

**Interfaces:**
- Produces: `render(index: Path, output: Path, model: "base"|"distilled", adapter: Path | None, seeds: int = 2) -> None`, writing `<output>/<case_id>-s<k>.png` and `protocol.json`; `average(paths: list[Path], output: Path) -> None`.

- [ ] **Step 1: Write failing tests:** the average of three adapters equals the element-wise mean; mismatched keys raise `ValueError`; the output dtype is BF16.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** `render` follows `render_female_test.py`: one process per image, existing images skipped, stops if `protocol.json` differs. Distilled uses `--model_version klein-4b --infer_steps 4`; base uses 50 steps, guidance 4.0. Seed for image *k* is the case seed + 100000 × *k*.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Render one case twice.** Expected: the second call renders nothing.
- [ ] **Step 6: Commit.**

### Task 4: Evaluation

**Files:** Create `scripts/eval_vton.py`, `scripts/sheet_vton.py`, `tests/test_eval_vton.py`.

**Interfaces:**
- Consumes: `face_tools`, `face_arcface.py`, render folders from Task 3, metric packages in `models/.cache/metrics`.
- Produces: `per-image.csv` and `summary.csv` with `face_input, face_target, face_lpips, face_l1, face_fid, face_kid, garment_dino, pose, lpips, fid, missed_faces`; `compare(a: Path, b: Path) -> dict` with mean difference and 95% range.

- [ ] **Step 1: Write failing tests:**
  - An image compared with itself: `face_input ≥ 0.999`, `face_l1 ≤ 0.001`, `face_lpips ≤ 0.001`.
  - Changing only pixels outside the inner face changes `face_input` by less than 0.02.
  - A blank output gives `face_input = 0.0` and `missed_faces = 1`.
  - Averages are per person first: persons with scores `[1, 1, 1]` and `[0]` give `0.5`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Face chips are 128×128. The clothing area runs from the chin to the lowest non-background pixel. DINOv2 is `facebook/dinov2-base`; pose is torchvision `keypointrcnn_resnet50_fpn`. The range comes from 4,000 resamples of people.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Score the old 20 pairs** (base, female-only 800, Face L1 800). Expected face-only values near the earlier check: targets 0.80, base 0.64, female-only 0.66.
- [ ] **Step 6: Blind sheets.** `sheet_vton.py` mixes two models in random order, labels them only A/B, and saves the key in a separate file.
- [ ] **Step 7: The user checks** whether the scores agree with their eyes. Drop any metric that does not.
- [ ] **Step 8: Commit.**

### Task 5: Trainer

**Files:** Create `scripts/train_vton.py`, `scripts/train_vton.ps1`, `configs/klein-4b-r16-v2.toml`, `tests/test_train_vton.py`.

**Interfaces:**
- Consumes: `PreviewTrainer`, `latent_face_map`, `check_captions`, `faces.json`.
- Produces: `VtonTrainer(PreviewTrainer)`; options `--face_weight` (default 1.0) and `--preview_model base|distilled`; launcher `train_vton.ps1 -RunName -Prepared -FaceWeight -PreviewModel -MaxSteps -Smoke`.

- [ ] **Step 1: Write failing tests** on `weighted_mse(pred, target, face_map)`:
  - with a map of ones, it equals `F.mse_loss` exactly;
  - with constant error everywhere, the result does not change with face weight;
  - with error only in the face, weight 5 gives a larger loss than weight 1.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Override `compute_loss`; attach case IDs as `FaceCropBatchManager` does. Write `loss.csv` per step: item, noise, loss, face-area loss. Preview cases come from the fixed list of five.
- [ ] **Step 4: Distilled previews.** At each preview, load the distilled model in scaled FP8, apply the current LoRA weights, render with cached text, and free it. If this does not fit in memory, render the previews after training instead and say so in the log.
- [ ] **Step 5: Launcher.** Refuse an existing run folder, run `check_captions`, check caches, and save the settings used.
- [ ] **Step 6: Run the tests.** Expected: PASS.
- [ ] **Step 7: Commit.**

### Task 6: Small checks, then the runs

- [ ] **Step 1: S5 memory.** 10 steps each for `none`, `256`, and `512`. Record peak memory and seconds per step.
- [ ] **Step 2: S4 overfit, baseline.** 4 pairs, 300 steps. Pass: each face within 0.03 of its own target's score.
- [ ] **Step 3: Run 0.** `none`, face weight 1. Average, render, score, and make the blind sheet.
- [ ] **Step 4: S4 with `256` and `512`,** then **Run 1** with the better one (256 if equal).
- [ ] **Step 5: Run 2** with face weight 5, on the best version so far.
- [ ] **Step 6: Add results to `experiment_report.md`** after each run, and decide with the user whether Run 3 is needed.
