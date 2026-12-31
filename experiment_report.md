# Virtual try-on experiment report

**Updated 31 December 2026** · Workspace `D:\Milad\Training\FLUX2`

The project tests whether a local image-editing model can put a traditional outfit on a person while preserving the person’s face, pose, and background. On the shared **20-pair female-only test set**, Face L1 achieved the lowest LPIPS (**0.3032**, step 400), and the standard female-only run achieved the lowest FID (**56.51**, step 800). The ArcFace follow-up improved its held-out one-step identity loss, while face similarity on fully generated images peaked early and finished close to the frozen base. Running the Face L1 adapter on the **distilled** Klein 4B model (4 steps) kept LPIPS level with the 50-step result and raised ArcFace similarity to the input face from **0.657** to **0.737** (Section 8).

## 1. Dataset and preprocessing

The source dataset contains **152 triplets** after four `v2` targets were excluded. Each triplet has a person photo, a garment photo, and a ground-truth photo of the person wearing the garment. We checked target filenames against their reference IDs and corrected two filenames in the manifest. The model sees the person as **image 1** and the garment as **image 2**. The ground truth supplies training supervision. [Source manifest](data/dataset.json) · [Data preparation](scripts/prepare_data.py)

We standardized all three images to **768 × 1024 pixels**. The preparation script applies EXIF orientation, preserves aspect ratio, and pads the canvas so full-length skirts, feet, and headgear stay in frame. Garment images use white padding, and person and target images use gray. `resolution` controls the target size and `control_resolution` controls the reference size. Both use the same dimensions, with fixed-size batches and bucketing disabled. The resolution balances visible garment detail with the cost of processing three images per example. [Female-only dataset config](data/prepared-768x1024-female/train.toml) · [Preparation and training manual](TRAINING_MANUAL.md)

We recorded metadata for all **108 person images** and **90 garment images**. Person IDs 001–083 and garment IDs 001–064 are labeled female. Higher IDs in each collection are labeled male. Person IDs 084–100 were labeled female until 27 December 2026, so the initial, `prompts2`, and `prompts3` runs used women’s captions for some of these men. The source manifest and shared split are corrected. The female-only runs contain none of these people. Garment metadata also records `puffy_lower_part`. It marks 54 female garments as puffy and records the ten exceptions as 006, 007, 009, 017, 020, 033, 054, 055, 056, and 057. [Person metadata](data/persons.json) · [Garment metadata](data/garments.json)

## 2. Architecture and training decisions

We selected **FLUX.2 Klein Base 4B**, an undistilled rectified-flow transformer with native multi-reference editing. It accepts both references and an edit instruction in the same model. The 4B generator and a low-rank adapter make the experiment practical on our RTX 5060 Ti with 16 GiB VRAM and 16 GB system RAM. The local stack uses Windows, Python 3.12, Musubi Tuner v0.3.6, and the PyTorch 2.11 cu128 wheel with its bundled CUDA runtime. [Black Forest Labs model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) · [Workspace requirements](requirements.txt)

| Component | Role | Local weight size |
| --- | --- | ---: |
| FLUX.2 Klein Base DiT | Predicts the flow velocity for the target latent | 7.751 GB |
| Qwen3-4B text encoder | Encodes the edit instruction in two weight shards | 8.045 GB |
| FLUX.2 VAE | Encodes images and decodes the final generated latent | 0.336 GB |
| **Total frozen weights** | Disk footprint across all four files | **16.132 GB** |
| Rank-16 LoRA | Trainable adapter, exported in BF16 | 0.046 GB |

The VAE encodes the person, garment, and target once, and Qwen3 encodes each caption once. Training loads the cached tensors and samples fresh noise and a timestep for the target on each visit. The DiT predicts the target’s flow velocity conditioned on both references and text. At inference it denoises a new target latent, and the VAE decodes the result. Caching keeps the encoders out of the optimizer loop and lets us reuse data across matching experiments. [Caching script](scripts/cache.ps1) · [FLUX.2 trainer](tools/musubi-tuner/src/musubi_tuner/flux_2_train_network.py)

| Decision | Setting and rationale |
| --- | --- |
| LoRA capacity | Rank 16 and alpha 16 give unit scaling and **23.10 million trainable parameters**, verified from the saved adapter. The frozen generator has about 3.88 billion parameters. The small adapter limits optimizer memory and is a reasonable starting capacity for this dataset. |
| LoRA placement | Musubi applies 80 LoRA modules across attention and feed-forward projections in the DiT’s five double-stream blocks and 20 single-stream blocks. This gives the adapter access to image and text interactions inside the DiT. |
| Training objective | We use latent velocity MSE with `flux2_shift` timesteps and equal loss weighting. The target velocity is `noise - clean_latent`. At 768 × 1024 the packed grid is 48 × 64, or 3,072 tokens per image. The loss is computed on the target tokens, and LPIPS is used for evaluation. |
| Optimizer and schedule | AdamW with weight decay 0.01 and gradient norm cap 1.0. The learning rate warms up linearly for 50 optimizer steps and then stays at `1e-4`. Warm-up eases the early updates, and retaining the schedule across runs makes the comparison easier to interpret. |
| GPU memory | Batch size 1, gradient accumulation 1, BF16 compute, scaled FP8 for eligible frozen DiT weights, PyTorch SDPA, and gradient checkpointing. The recorded runs use zero DiT blocks swapped to CPU. The VAE and text encoder are handled separately for caching and preview generation. |
| Checkpoint and preview cadence | Save an adapter and training state every 100 optimizer steps. The latest trainer renders five base previews before attaching the LoRA and uses the same cases, captions, and seeds at each checkpoint. The training and preview-selection seed is 42. |

The initial smoke measurement was about **15 seconds per optimizer step** at this shape. A preview is a separate generation job with 50 sequential denoising steps and classifier-free guidance, so five previews can take roughly **25–30 minutes**. Checkpoint intervals count optimizer updates and omit time spent rendering previews. [Training config](configs/klein-4b-r16.toml) · [LoRA implementation](tools/musubi-tuner/src/musubi_tuner/networks/lora_flux_2.py) · [Preview trainer](scripts/train_with_previews.py) · [Black Forest Labs editing LoRA example](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora#train-an-edit-lora)

## 3. Experiment history

| Experiment | Train / val / test | What changed | Status |
| --- | --- | --- | --- |
| Initial run | 122 / 15 / 15 | The split held out person IDs. Nine garment IDs appeared in both train and test. Women’s captions specified hijab and wrist and ankle coverage. Other captions used “Dress the person.” | Completed 1,000 updates with 10 checkpoints. |
| `prompts2` | 129 / — / 20 | Switched to train and test splits with disjoint person and garment IDs. Three pairs crossed the split boundary. Men’s captions used “Dress the man.” The first puffiness rule applied the instruction to the ten garment IDs. Baseline previews were integrated into training startup. | Three base previews and no saved LoRA checkpoint in the run folder. |
| `prompts3` | 129 / — / 20 | Reversed the puffiness rule. Women’s captions added the instruction for garments outside the ten-ID exception list. Reused the image latents and rebuilt the caption embeddings for the corrected prompts. | Completed 1,000 updates with 10 checkpoints. |
| Female-only | 76 / — / 20 | Filtered to triplets whose person **and** garment are labeled female. Kept the matching `prompts3` captions and chose a new grouped split. Started with a fresh LoRA and resumed from the 500-step training state for 500 more updates. | Completed 1,000 updates with 10 checkpoints. Evaluated all checkpoints on 20 test pairs. |
| Female-only Face L1 | 76 / — / 20 | Added a decoded face-crop loss at eligible noise levels. Started with a fresh LoRA and resumed from step 800 for 200 more updates. | Completed 1,000 updates. Evaluated all 10 checkpoints on the five previews and the full 20-pair test. |
| Female-only Face L1 + ArcFace | 76 / — / 20 | Added a frozen face-embedding loss alongside RGB L1 to supervise identity directly. Trained a fresh rank-16 LoRA on the same captions and split. | Completed 1,000 updates and evaluated the frozen base and all 10 checkpoints on the full 20-pair test. |
| Distilled Klein test | — / — / 20 | No training. Rendered the frozen distilled model and the Face L1 step-800 adapter at 4 steps on the female-only test pairs. | Completed. Distilled Klein is now used for previews and evaluation. |
| Checkpoint averaging test | — / — / 20 | No training. Averaged the Face L1 adapters at steps 800, 900, and 1,000 and rendered them on distilled Klein. | Completed. The average matched the mean of the three. |
| Memory and speed test | 10 / — / — | Added a face close-up as a third reference image, at 256 or 512 pixels, with and without the decoded face loss. Six runs of 10 steps. | Completed. All six fit on the 16 GB card. |
| Robe and prompt test | — / — / 4 | No training. Compared flat and worn-style garment photos, and old and new prompts, on distilled Klein with and without the Face L1 adapter. | Completed. New prompts with flat photos are used from now on. |
| Overfit test | 4 / — / — | Trained on four pairs for 300 steps with a falling learning rate, then again for 1,000 steps at a constant rate. | Completed. Women's outfits matched from about step 600. Faces did not become exact copies. |

The female-only filter retained **100 of 152** triplets. Four of those 100 crossed the new split boundary and were left out. Training contains 22 person IDs and 42 garment IDs. Testing contains seven person IDs and 15 garment IDs, with zero person or garment ID overlap with training. The test set retains all six eligible `prompts3` test pairs for a matched comparison later. Both training caches were reused after verifying identical prepared image bytes and caption text. [Initial train index](data/prepared-768x1024/train-index.csv) · [Prompts3 test index](data/prepared-768x1024-prompts3/test-index.csv) · [Female-only source manifest](data/dataset-female.json) · [Female-only split plan](configs/female-test.json) · [Excluded pairs](data/prepared-768x1024-female/excluded-cross-split.csv)

The female-only split has two prompt templates. Both place the outfit from image 2 on the woman in image 1, require hijab and wrist and ankle coverage, and ask to preserve her face, pose, and background. The puffy template adds the sentence “Give the dress a slightly puffy silhouette from the waist down.” This subset agrees with the garment-level puffiness labels. In the broader `prompts3` test set, 12 saved prompts request puffiness for garments later marked `puffy_lower_part: false`. [Female-only train index](data/prepared-768x1024-female/train-index.csv) · [Female-only test index](data/prepared-768x1024-female/test-index.csv)

| Prompt template | Female-only train | Female-only test |
| --- | ---: | ---: |
| Outfit transfer with slightly puffy lower part | 66 | 17 |
| Standard outfit transfer | 10 | 3 |

## 4. Initial and Prompts3 results

### Checkpoint screening on each run’s own five previews

Each run’s base and checkpoints used the same five pairs, prompts, and seeds at 768 × 1024, with **50 denoising steps and CFG 4.0**. We cropped the generated panel from each saved preview and verified the paired ground-truth pixels. Mean **LPIPS-Alex** measures perceptual distance to the paired ground truth. **FID** compares distributions of Inception features. Lower is better for both. The initial and `prompts3` columns use different preview sets and their own saved captions, so each column should be read against its own base row. [LPIPS paper](https://arxiv.org/abs/1801.03924) · [Initial preview scores](eval/tryon-r16-768x1024-prompts3/initial-preview-metrics/metrics.csv) · [Prompts3 preview scores](eval/tryon-r16-768x1024-prompts3/preview-metrics/metrics.csv)

| Checkpoint | Initial LPIPS ↓ | Initial FID ↓ | Prompts3 LPIPS ↓ | Prompts3 FID ↓ |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.3541 | 159.03 | 0.3243 | 107.00 |
| 100 | 0.2878 | **94.60** | 0.2997 | 77.64 |
| 200 | 0.3407 | 133.30 | 0.2866 | 91.56 |
| 300 | 0.3268 | 116.32 | **0.2760** | 77.54 |
| 400 | 0.3391 | 148.98 | 0.2827 | **61.90** |
| 500 | 0.3424 | 148.27 | 0.3270 | 86.94 |
| 600 | 0.3213 | 116.19 | 0.3563 | 77.69 |
| 700 | **0.2650** | 95.87 | 0.3284 | 66.81 |
| 800 | 0.3387 | 127.45 | 0.3374 | 84.43 |
| 900 | 0.3325 | 125.29 | 0.3020 | 72.29 |
| 1,000 | 0.2898 | 100.02 | 0.3075 | 70.34 |

We selected **initial step 700** and **`prompts3` step 300** for the head-to-head because they had the lowest paired LPIPS on their respective previews. Step 400 remained a useful visual reference for `prompts3` because it had the lowest preview FID.

![Five Prompts3 preview cases showing the person, garment, base model, steps 300 and 400, and ground truth](eval/tryon-r16-768x1024-prompts3/preview-metrics/comparison.jpg)

### Head-to-head on four shared holdouts

All four cases contain a person ID and garment ID held out of **both** training runs. The base, initial step 700, and `prompts3` step 300 received exactly the same `prompts3` test captions, person images, garment images, and seeds. This comparison used **20 denoising steps, CFG 4.0, and LoRA strength 1.0** for the adapters. [Case and inference manifest](eval/tryon-r16-768x1024-prompts3/shared-holdout/cases.json) · [Aggregate scores](eval/tryon-r16-768x1024-prompts3/shared-holdout/metrics.csv) · [Per-case scores](eval/tryon-r16-768x1024-prompts3/shared-holdout/per-case-lpips.csv)

| Model | Mean LPIPS ↓ | FID ↓ | LPIPS wins against base |
| --- | ---: | ---: | ---: |
| Frozen FLUX.2 Klein Base 4B | 0.3375 | 186.19 | — |
| Initial LoRA, step 700 | **0.2802** | 81.66 | 3 of 4 |
| Prompts3 LoRA, step 300 | 0.2812 | **75.37** | 4 of 4 |

![Shared holdouts showing the input references, frozen base, initial LoRA, Prompts3 LoRA, and ground truth](eval/tryon-r16-768x1024-prompts3/shared-holdout/comparison.jpg)

Both adapters improved mean LPIPS over the base by about **17%** on these pairs. The `prompts3` adapter beat the first adapter on three cases, while the initial adapter’s larger win on `081-077-056` gave it a marginally lower mean. In that gold-dress example the initial adapter preserved the scarf and hand pose more closely. In `138-099-085`, both adapters reproduced the hat and vest while the base produced a different outfit and changed the face. The four-pair average is nearly tied between adapters. FID is descriptive at four or five images, and the four shared holdouts are the scope of this head-to-head. [FID sample-size study](https://arxiv.org/abs/1911.07023)

## 5. Female-only results

### Training and evaluation

The first stage trained for 500 optimizer updates from the frozen FLUX.2 Klein Base 4B with a fresh adapter. The second stage restored the step-500 training state and ran 500 additional updates on the same 76 triplets. Both stages used the rank-16 LoRA, latent velocity MSE, and memory settings in Section 2. At batch size 1, 500 updates correspond to about 6.6 passes over the training set and 1,000 to about 13.2. The continuation folder is named `tryon-r16-768x1024-female-to600`. Its checkpoint names count from the restart, so local step 300 is cumulative step 800 and local step 500 is cumulative step 1,000. [First-stage invocation](runs/tryon-r16-768x1024-female/invocation.json) · [Continuation invocation](runs/tryon-r16-768x1024-female-to600/invocation.json)

We scored the five saved training previews at each checkpoint. For the full test, the standalone renderer generated **220 new images** across the frozen base and ten checkpoints on the same 20 held-out pairs. For each pair it kept the person and garment references, caption, and seed fixed at **768 × 1024, 50 denoising steps, and CFG 4.0**, with LoRA strength 1.0 where applicable. The full test includes the five preview pairs. It uses its own renders and base scores. [Preview case list](runs/tryon-r16-768x1024-female/previews/test-cases.json) · [Full-test inference protocol](eval/tryon-r16-768x1024-female/test-metrics/renders/protocol.json) · [Renderer](scripts/render_female_test.py) · [Metric evaluator](scripts/evaluate_female_checkpoints.py)

### Checkpoint scores

| Cumulative step | Preview LPIPS ↓ (5 pairs) | Preview FID ↓ (5 pairs) | Full-test LPIPS ↓ (20 pairs) | Full-test FID ↓ (20 pairs) |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | 0.3073 | 93.04 | 0.3301 | 67.60 |
| 100 | 0.2984 | 79.65 | 0.3101 | 58.23 |
| 200 | 0.3464 | 78.17 | 0.3397 | 57.88 |
| 300 | 0.3119 | 69.80 | 0.3244 | 57.19 |
| 400 | **0.2940** | 74.99 | 0.3120 | 64.62 |
| 500 | 0.3456 | 59.59 | 0.3538 | 67.97 |
| 600 | 0.3472 | 80.93 | 0.3573 | 71.44 |
| 700 | 0.3324 | 67.72 | 0.3402 | 69.09 |
| **800** | 0.3104 | 60.72 | **0.3051** | **56.51** |
| 900 | 0.3142 | 68.42 | 0.3059 | 57.95 |
| 1,000 | 0.3148 | **54.05** | 0.3310 | 60.87 |

Step **800** improved on the frozen base by **0.0250 LPIPS** (7.6%) and **11.10 FID** (16.4%) on the full test. It reduced paired LPIPS on **16 of 20** cases. The step-500 restart point scored slightly worse than the base on both metrics. By step 1,000, LPIPS and FID had fallen by **0.0228** and **7.10** from step 500, respectively. Relative to the base, step 1,000 had lower FID by 6.74 and higher LPIPS by 0.0009. [Five-pair preview scores](eval/tryon-r16-768x1024-female/checkpoint-metrics/metrics.csv) · [Full-test scores](eval/tryon-r16-768x1024-female/test-metrics/metrics.csv) · [Per-case test LPIPS](eval/tryon-r16-768x1024-female/test-metrics/per-case-lpips.csv)

On the **15 pairs outside the previews**, mean LPIPS was **0.3320** for the base, **0.3619** at step 500, **0.3055** at step 800, **0.3025** at step 900, and **0.3243** at step 1,000. Step 800 led across all 20 pairs and step 900 had the lowest mean on these 15. With 20 images and seven distinct people, FID is a descriptive comparison for this split. The earlier adapter comparison in Section 4 used four pairs and 20 denoising steps. A matched comparison of `prompts3` and the female-only adapter on their six shared test pairs is still pending. [Female-only test index](data/prepared-768x1024-female/test-index.csv) · [FID sample-size study](https://arxiv.org/abs/1911.07023)

### Full-test samples

The rows show the two largest LPIPS improvements and the largest regression for step 800 versus the frozen base. All three are outside the five preview pairs. The last two use garment 027 on different people.

![Three female-only test cases showing the person and garment references, frozen base, steps 500, 800 and 1000, and ground truth](eval/tryon-r16-768x1024-female/test-metrics/comparison.jpg)

| Test pair | Base LPIPS ↓ | Step 800 LPIPS ↓ | Visible difference |
| --- | ---: | ---: | --- |
| `081-077-056` | 0.3767 | 0.2771 | Step 800 retains the extended hand and tan scarf. The base switches to a black scarf and lowers the hand. |
| `044-072-027` | 0.3143 | 0.2216 | Step 800 matches the reference red scarf and preserves the purse. The base generates a white scarf and drops the purse. |
| `080-077-027` | 0.4159 | 0.4945 | Step 800 retains the outstretched tan scarf and a short hem, while the target shows the person holding the red skirt. |

LPIPS reflects similarity to the entire target image. For example, the step-800 output and target of `044-072-027` both show some hair despite the caption asking for full hair coverage. The score therefore needs visual review alongside face preservation, garment detail, and coverage.

## 6. Female-only Face L1 results

### What changed from the standard female-only run

The standard run trained with latent velocity MSE. The Face L1 trainer adds a pixel loss to give the face region direct supervision. OpenCV YuNet detected a face in all **76 prepared training targets**. We ran detection once on the CPU and saved a padded square around each face. During training, the loss uses the same coordinates on the decoded prediction and ground truth. At noise fractions `t ≤ 0.5`, the trainer estimates the clean latent as `z_t - t * v_pred`, decodes it, and adds **0.05 × mean absolute RGB error** over the crop to the velocity MSE. Restricting the crop loss to lower noise levels uses cleaner reconstructions for the RGB comparison. Gradients pass through the frozen BF16 VAE decoder to the LoRA, with decoder activation checkpointing to reduce memory use. [Face-crop manifest](data/prepared-768x1024-female/face-crops.json) · [Crop preparation](scripts/prepare_face_crops.py) · [Face L1 trainer](scripts/train_face_l1.py)

Both experiments started a fresh rank-16 LoRA from FLUX.2 Klein Base 4B and used the same 76 training triplets, 20 held-out pairs, captions, and cached training inputs. Both used 768 × 1024 for the two references and target, AdamW with the 50-step warmup and `1e-4` learning rate, and the same DiT memory settings from Section 2. Each completed 1,000 updates. The standard run resumed from step **500**, and the Face L1 run resumed from step **800**. The different resume points are part of the run history when comparing outcomes. [Standard training configuration](runs/tryon-r16-768x1024-female/train-config.toml) · [Face L1 training configuration](runs/tryon-r16-768x1024-female-face-l1/train-config.toml)

### Checkpoint lineage

The evaluator uses cumulative steps **100–800** from `tryon-r16-768x1024-female-face-l1`. The continuation restored the full step-800 training state. Its local checkpoints **100** and **200** are cumulative steps **900** and **1,000**. The first run also exported an adapter at step 900 before the corresponding training state finished saving. The checkpoint comparison follows the resumed branch from step 800. [First-stage invocation](runs/tryon-r16-768x1024-female-face-l1/invocation.json) · [Continuation invocation](runs/tryon-r16-768x1024-female-face-l1-to1000/invocation.json) · [Evaluator](scripts/evaluate_female_checkpoints.py)

### Recorded training losses

The continuation console recorded raw face L1 **0.088361** at local update 3 (cumulative **803**), on case `036-053-002` with noise fraction **0.378**. Its weighted contribution to the objective was **0.004418**. The console showed a running average of the combined training loss of about **0.317** near cumulative step 900 and **0.303** at the end of training. Those averages include the latent velocity MSE and the auxiliary loss on eligible updates. Both stages ran without a metric tracker, so there is no recorded per-update history for the face term. [Training configuration](runs/tryon-r16-768x1024-female-face-l1-to1000/train-config.toml)

### Face L1 measured at saved checkpoints

We replayed the training objective on eight fixed training triplets from eight different people, sampled with seed 42. Each triplet used the same cached inputs, target face crop, noise tensor, and noise fraction for every checkpoint. The four noise fractions were **0.20, 0.30, 0.40, and 0.50**, with two triplets at each level. The diagnostic uses the same one-step clean-latent estimate, VAE decoder, and RGB loss as the trainer. The mean is over eight triplets on the training split. [Loss measurement script](scripts/measure_face_l1_checkpoints.py)

| Cumulative step | Face L1 ↓ | Weighted face L1 ↓ | Latent velocity MSE ↓ | Combined loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | 0.078309 | 0.003915 | 0.541998 | 0.545914 |
| 100 | 0.075362 | 0.003768 | 0.532882 | 0.536650 |
| 200 | 0.075492 | 0.003775 | 0.531351 | 0.535126 |
| 300 | 0.074070 | 0.003703 | 0.530079 | 0.533782 |
| 400 | 0.073399 | 0.003670 | 0.528060 | 0.531730 |
| 500 | 0.073324 | 0.003666 | 0.526220 | 0.529886 |
| 600 | 0.073496 | 0.003675 | 0.525594 | 0.529269 |
| 700 | 0.072991 | 0.003650 | 0.524543 | 0.528193 |
| 800 | 0.073011 | 0.003651 | 0.523728 | 0.527379 |
| 900 | **0.072367** | **0.003618** | 0.522538 | 0.526157 |
| 1,000 | 0.072406 | 0.003620 | **0.521553** | **0.525174** |

Mean Face L1 was **6.77% lower** than the frozen base at step 800 and **7.59% lower** at step 900, the lowest measured value. It rose by less than **0.00004** at step 1,000 while latent velocity MSE continued to fall. Both resumed checkpoints reduced face error on all eight triplets relative to the base. These measurements describe the one-step decoded training loss on the fixed triplets. The five-preview scores compare fully denoised test images. [Loss by checkpoint](eval/tryon-r16-768x1024-female-face-l1/loss-probe/metrics.csv) · [Loss by triplet](eval/tryon-r16-768x1024-female-face-l1/loss-probe/per-probe.csv) · [Preview scores](eval/tryon-r16-768x1024-female-face-l1/checkpoint-metrics/metrics.csv)

### Full 20-pair test

We rendered all ten Face L1 checkpoints and reused the saved frozen-base images from the standard test. Both runs used the same prompts, reference images, targets, and per-case seeds at **768 × 1024**, with **50 denoising steps**, **CFG 4.0**, and **LoRA strength 1.0**. We verified the saved inference settings and input checksums. The scores cover **20 held-out pairs** per model. The five previews are part of these 20 pairs. On the five previews, Face L1 had its lowest LPIPS at step 400 (**0.2856**) and its lowest FID at step 900 (**61.51**). [Inference protocol](eval/tryon-r16-768x1024-female-face-l1/test-metrics/renders/protocol.json) · [Face L1 full-test scores](eval/tryon-r16-768x1024-female-face-l1/test-metrics/metrics.csv) · [Standard full-test scores](eval/tryon-r16-768x1024-female/test-metrics/metrics.csv) · [Preview scores](eval/tryon-r16-768x1024-female-face-l1/checkpoint-metrics/metrics.csv)

| Cumulative step | Standard LPIPS ↓ | Standard FID ↓ | Face L1 LPIPS ↓ | Face L1 FID ↓ |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | 0.3301 | 67.60 | 0.3301 | 67.60 |
| 100 | 0.3101 | 58.23 | 0.3071 | 61.17 |
| 200 | 0.3397 | 57.88 | 0.3485 | **56.67** |
| 300 | 0.3244 | 57.19 | 0.3287 | 63.45 |
| 400 | 0.3120 | 64.62 | **0.3032** | 62.45 |
| 500 | 0.3538 | 67.97 | 0.3560 | 67.30 |
| 600 | 0.3573 | 71.44 | 0.3089 | 57.53 |
| 700 | 0.3402 | 69.09 | 0.3188 | 61.01 |
| 800 | **0.3051** | **56.51** | 0.3037 | 57.26 |
| 900 | 0.3059 | 57.95 | 0.3142 | 58.00 |
| 1,000 | 0.3310 | 60.87 | 0.3334 | 59.87 |

Face L1 step **400** reduced mean LPIPS by **0.0269** relative to the frozen base and improved **17 of 20** pairs. The best LPIPS across the Face L1 run was **0.0019 lower** than the standard run’s best. The standard run’s best FID was **0.16 lower** than the best Face L1 FID. At matched step **800**, Face L1 lowered mean LPIPS by **0.0014** and had an FID **0.76 higher**. Face L1 step 800 improved LPIPS over the frozen base on **18 of 20** pairs and over standard step 800 on **9 of 20**. These mixed results show how a few large per-case differences can shift the mean. [Face L1 per-case LPIPS](eval/tryon-r16-768x1024-female-face-l1/test-metrics/per-case-lpips.csv) · [Standard per-case LPIPS](eval/tryon-r16-768x1024-female/test-metrics/per-case-lpips.csv)

Across the **15 pairs outside the previews**, the lowest mean LPIPS for Face L1 was **0.3042** at step 800. The standard run’s lowest mean on those pairs was **0.3025** at step 900. With 20 test pairs, FID describes this split. LPIPS measures the full image and includes changes in scarves, posture, garments, and faces. The scores provide an overall comparison, and the face crops below show local differences in the selected samples. [FID sample-size study](https://arxiv.org/abs/1911.07023)

### Matched test samples

The three rows are outside the five previews. They show the two largest LPIPS improvements and the largest regression for Face L1 step 800 relative to standard step 800. Face L1 step 400 is also shown because it had the lowest mean test LPIPS.

![Full-body reference images and matching outputs from the frozen base, standard step 800, Face L1 steps 800 and 400, and ground truth](eval/tryon-r16-768x1024-female-face-l1/test-metrics/comparison.jpg)

| Test pair | Standard 800 LPIPS ↓ | Face L1 800 LPIPS ↓ | Visible difference |
| --- | ---: | ---: | --- |
| `080-077-027` | 0.4945 | 0.4015 | Face L1 step 800 removes the trailing scarf from the outstretched hand and generates a wider skirt. The target shows the person lifting the skirt, which the generated hand pose misses. |
| `068-048-021` | 0.2469 | 0.1688 | Face L1 step 800 drapes the patterned scarf near the shoulders, closer to the target. Standard step 800 lets it hang to the hands. The small forehead decorations in the target are still missing. |
| `081-077-056` | 0.2771 | 0.3330 | Standard step 800 preserves the extended arm and tan scarf. Face L1 step 800 lowers the arm and gathers the scarf near the neck. |

For each row, we detected the face on the ground truth and applied the same padded square to the source reference and every output. The crops show changes in face appearance and scarf framing across checkpoints. They are a qualitative check on these three cases.

![Target-aligned face crops for the same three test pairs](eval/tryon-r16-768x1024-female-face-l1/test-metrics/face-crops-comparison.jpg)

## 7. Female-only Face L1 + ArcFace results

### What changed from Face L1

The previous run supervised the RGB pixels in a face crop. This experiment added ArcFace R50 cosine distance to supervise identity features alongside pixel appearance. It used the same `prompts3` captions, cached FLUX.2 inputs, **76 training triplets**, and **20 test pairs**. The test pairs cover seven people and 15 garments, with zero person or garment ID overlap with training. The experiment trained a fresh rank-16 LoRA from the frozen base for **1,000 updates**, with a checkpoint every 100 updates and the optimizer and schedule in Section 2. [Run configuration](runs/tryon-r16-768x1024-female-face-l1-arcface/train-config.toml) · [Invocation](runs/tryon-r16-768x1024-female-face-l1-arcface/invocation.json) · [Test index](data/prepared-768x1024-female/test-index.csv)

At noise fractions `t ≤ 0.5`, the trainer estimates the clean latent as `z_t - t * v_pred` and decodes it once. It adds **0.05 × RGB face L1** and **0.01 × ArcFace cosine distance** to the latent velocity MSE. YuNet supplies a padded face box and five landmarks on the ground-truth target. We cache its alignment and embedding and apply that same alignment to the decoded prediction. The frozen VAE decoder and ArcFace network pass gradients back to the LoRA. At higher noise fractions, the objective uses velocity MSE alone. The fixed alignment keeps the embedding comparison in the target frame, and the low-noise gate keeps supervision on cleaner reconstructions. [Training code](scripts/train_face_l1.py) · [Target embedding cache](scripts/prepare_arcface_targets.py) · [Training manual](TRAINING_MANUAL.md#face-l1-plus-arcface)

### Training losses and held-out reconstruction

Both face terms were active on **155 of 1,000 updates**. Across all updates, their weighted contributions averaged **0.000597** for RGB L1 and **0.000309** for ArcFace. On eligible updates, raw ArcFace distance averaged **0.210** in steps 1–200 and **0.189** in steps 801–1,000. The sampled cases and noise levels vary across these training windows. [Per-update training losses](runs/tryon-r16-768x1024-female-face-l1-arcface/face-loss.csv)

For a controlled test, we replayed one denoising prediction at noise fractions **0.20 and 0.40** for every test pair. Each model saw the same noise draws, giving **40 probes per checkpoint**. Here, ArcFace distance compares the one-step decoded face to the **ground-truth target**. The fully generated image evaluation below compares the generated face to the **input person**. [Held-out probe protocol](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/loss-probe/test/protocol.json) · [All checkpoint losses](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/loss-metrics.csv)

| Checkpoint | Total loss ↓ | Flow MSE ↓ | One-step face L1 ↓ | One-step ArcFace distance ↓ |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | 0.569728 | 0.564759 | 0.069146 | 0.151179 |
| 100 | 0.562857 | 0.557961 | 0.068043 | 0.149409 |
| 200 | 0.560734 | 0.555890 | 0.067683 | 0.145967 |
| 300 | 0.558045 | 0.553231 | 0.067011 | 0.146389 |
| 400 | 0.557123 | 0.552343 | 0.066934 | 0.143286 |
| 500 | 0.555781 | 0.551017 | 0.066823 | 0.142319 |
| 600 | 0.554821 | 0.550061 | 0.066642 | 0.142710 |
| 700 | 0.553381 | 0.548644 | 0.066844 | 0.139523 |
| 800 | 0.553827 | 0.549110 | 0.066891 | **0.137210** |
| 900 | 0.552534 | 0.547775 | 0.066948 | 0.141224 |
| 1,000 | **0.552345** | **0.547634** | **0.066507** | 0.138562 |

### Full 20-pair test

We generated 200 images across the ten checkpoints and reused the 20 frozen-base renders. All models used the same references, captions, and per-case seeds as the preceding female-only runs, at **768 × 1024**, **50 denoising steps**, and **CFG 4.0**. Rendered face L1 is RGB error inside the ground-truth face box, so it also responds to changes in face position, lighting, and nearby scarf pixels. ArcFace similarity compares independently aligned generated and input faces. All 20 faces were scored at every checkpoint. [Inference protocol](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/renders/protocol.json) · [Combined metrics](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/all-metrics.csv) · [Identity evaluator](scripts/evaluate_face_identity.py)

| Checkpoint | FID ↓ | LPIPS ↓ | Rendered face L1 ↓ | ArcFace similarity ↑ |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | 67.60 | 0.3301 | 0.4553 | 0.6086 |
| 100 | 61.71 | **0.3142** | **0.3786** | 0.6715 |
| 200 | 58.98 | 0.3607 | 0.4085 | **0.6946** |
| 300 | **58.85** | 0.3387 | 0.4283 | 0.5555 |
| 400 | 90.72 | 0.3737 | 0.5035 | 0.5462 |
| 500 | 76.99 | 0.3613 | 0.5006 | 0.5886 |
| 600 | 65.77 | 0.3374 | 0.4738 | 0.5789 |
| 700 | 63.24 | 0.3205 | 0.4491 | 0.5586 |
| 800 | 60.15 | 0.3319 | 0.4417 | 0.5985 |
| 900 | 60.92 | 0.3614 | 0.5568 | 0.5113 |
| 1,000 | 74.08 | 0.3584 | 0.4325 | 0.6115 |

### Comparison with the preceding runs

| Run | Best FID ↓ | Best LPIPS ↓ | Mean FID ↓ | Mean LPIPS ↓ | Mean rendered face L1 ↓ | Mean ArcFace similarity ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard female-only | **56.51** at 800 | 0.3051 at 800 | 62.17 | 0.3279 | 0.3979 | 0.6226 |
| Face L1 | 56.67 at 200 | **0.3032** at 400 | **60.47** | **0.3223** | **0.3913** | **0.6458** |
| Face L1 + ArcFace | 58.85 at 300 | 0.3142 at 100 | 67.14 | 0.3458 | 0.4573 | 0.5915 |

Each mean covers the ten checkpoints from step 100 through 1,000. We scored the saved standard-run renders with the same YuNet crop and ArcFace embedding procedure. Face L1 improved average face metrics and lowered FID at every checkpoint relative to the frozen base. The standard step 800 remained the strongest overall checkpoint, with the lowest FID and rendered face L1 (**0.3331**) and LPIPS within **0.002** of the best observed value. [Standard image metrics](eval/tryon-r16-768x1024-female/test-metrics/metrics.csv) · [Face L1 image metrics](eval/tryon-r16-768x1024-female-face-l1/test-metrics/metrics.csv) · [Face metrics and detection coverage](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/identity-metrics.csv)

The extra identity term improved one-step reconstruction through the end of training. On finished images it improved mean identity similarity over the matched Face L1 checkpoint at steps **100 and 200**. Face L1 scored higher at the other eight matched checkpoints. At step 1,000, the ArcFace run’s one-step identity loss had fallen from **0.1512 to 0.1386**, while its finished-image similarity was **0.6115** against the frozen base’s **0.6086**. Both FID and LPIPS at that checkpoint were worse than the frozen base. These results describe three runs on 20 pairs from seven people, so the small score differences are sensitive to case selection. [Paired similarity comparison](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/paired-identity.csv) · [Per-case scores](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/per-case-identity.csv)

### Face and full-body comparisons

These three test pairs show the frozen base and ArcFace checkpoints **100, 200, 400, and 1,000** alongside their references. The face grid uses the same renders in the same row order, with a padded crop centered on each detected face.

![Full-body try-on samples for three test pairs showing the person and garment references, ground truth, frozen base, and four ArcFace checkpoints](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/arcface-body-sample-grid.jpg)

![Face crops from the same three ArcFace test pairs and checkpoints, with the input face and ground truth for comparison](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/arcface-face-sample-grid.jpg)

At step 100, ArcFace preserves a smile and hairline closer to the input on `081-077-056`, where similarity rises from **0.419** with Face L1 to **0.777**. At step 400 on `076-021-050`, the generated eye and forehead appearance differs more from the input, and similarity falls from **0.695** to **0.218**. The complete grids below cover all ten checkpoints in the same test-case order across runs.

| Run | Face grid | Full-body grid |
| --- | --- | --- |
| Standard female-only | [20 test pairs](eval/tryon-r16-768x1024-female/test-metrics/checkpoint-face-grid.png) | [20 test pairs](eval/tryon-r16-768x1024-female/test-metrics/checkpoint-full-body-grid.png) |
| Face L1 | [20 test pairs](eval/tryon-r16-768x1024-female-face-l1/test-metrics/checkpoint-face-grid.png) | [20 test pairs](eval/tryon-r16-768x1024-female-face-l1/test-metrics/checkpoint-full-body-grid.png) |
| Face L1 + ArcFace | [20 test pairs](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/checkpoint-face-grid.png) | [20 test pairs](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/checkpoint-full-body-grid.png) |

## 8. Distilled Klein inference test

### Question and setup

A 50-step render takes about **5–6 minutes per image**, which makes previews and full tests slow. FLUX.2 Klein 4B also ships as a **distilled** model with the same architecture and separate weights, meant for **4 steps at guidance 1.0**. We tested whether the Face L1 adapter, trained on the base model, still works when loaded on the distilled one. No training took place.

We rendered the female-only test set of **20 pairs from seven people** with the same references, captions, per-case seeds, and **768 × 1024** size as the earlier runs. The adapter is Face L1 **step 800** at strength 1.0. The 50-step renders (CFG 4.0) are the ones from Section 6. Each distilled image took about **35 seconds**, including model loading. We also rendered five pairs at strengths 0.8 and 1.2. Their scores were close to strength 1.0, so we kept 1.0. [Renderer](eval/s1-distilled-klein/run.py) · [Render log](eval/s1-distilled-klein/run.log) · [Official distilled weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)

### Results

| Model | Steps | FID ↓ | LPIPS ↓ | Rendered face L1 ↓ | ArcFace vs input ↑ | Inner face vs input ↑ | Inner face vs target ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen base | 50 | 67.60 | 0.3301 | 0.4553 | 0.609 | 0.642 | 0.570 |
| Frozen distilled | 4 | 63.69 | 0.3232 | 0.4661 | 0.604 | 0.618 | 0.547 |
| Face L1 800 on base | 50 | **57.26** | 0.3037 | 0.3684 | 0.657 | 0.630 | 0.590 |
| **Face L1 800 on distilled** | **4** | 59.27 | **0.3015** | **0.3614** | **0.737** | **0.718** | **0.638** |

FID, LPIPS, rendered face L1, and **ArcFace vs input** use the same definitions as Sections 6 and 7. **Inner face** is a stricter ArcFace score added for this test: the aligned face is masked to an oval, so scarves and headwear do not count towards similarity. "Vs target" compares the output with the ground-truth photo. The ground-truth photos themselves score **0.802** inner face against the input, which is a practical reference point for this set. All faces were detected. [Scores](eval/s1-distilled-klein/metrics.csv) · [Per-case scores](eval/s1-distilled-klein/per-case.csv) · [Scoring script](eval/s1-distilled-klein/score.py)

Paired differences for Face L1 800 on distilled, with 95% bootstrap intervals over the 20 pairs:

| Compared with | Score | Mean difference | 95% interval | Pairs improved |
| --- | --- | ---: | --- | ---: |
| Same adapter, 50 steps | Inner face vs input | +0.088 | +0.049 to +0.130 | 18 of 20 |
| Same adapter, 50 steps | Inner face vs target | +0.049 | +0.010 to +0.088 | 14 of 20 |
| Same adapter, 50 steps | ArcFace vs input | +0.080 | +0.046 to +0.116 | 17 of 20 |
| Same adapter, 50 steps | LPIPS | −0.002 | −0.019 to +0.013 | 10 of 20 |
| Distilled without adapter | Inner face vs input | +0.100 | +0.060 to +0.141 | 18 of 20 |
| Distilled without adapter | LPIPS | −0.022 | −0.029 to −0.014 | 18 of 20 |

### Reading the results

- The adapter **transfers to the distilled model**. It improves LPIPS and face similarity over the distilled model alone.
- Against the 50-step render of the same adapter, **face similarity is higher**, LPIPS is level, and FID is 2.0 higher (worse).
- Visual review agreed: the outputs looked better. Some errors remain, for example extra outer wraps over the outfit (`088-081-064`), a white scarf where the target's is light blue (`076-021-050`), and a skirt that is not held up as in the target (`080-077-027`).
- The 20 pairs come from only seven people with one seed each, so the intervals are likely narrower than the true uncertainty.
- The adapter used here was trained before we found that five female training pairs had the wrong person as the reference photo (person 003 in place of 006). Those pairs are now corrected in the data.

**Decision:** use distilled Klein (4 steps) for training previews and evaluation. Training stays on the base model.

![Eight test pairs showing the person, garment, frozen base at 50 steps, frozen distilled, Face L1 at 50 steps, Face L1 on distilled, and ground truth](eval/s1-distilled-klein/s1-distilled-comparison.jpg)

![Face crops for eight test pairs showing the input, Face L1 at 50 steps, Face L1 on distilled, and ground truth](eval/s1-distilled-klein/s1-distilled-faces.jpg)

## 9. Checkpoint averaging test

Checkpoint scores move up and down between saves, so we tested whether averaging saved adapters gives a steadier final model. We took the element-wise mean of the Face L1 adapters at cumulative steps **800, 900, and 1,000** and rendered it, along with steps 900 and 1,000, on distilled Klein under the Section 8 settings (4 steps, the same 20 pairs, captions, and seeds). Step 800 reuses the Section 8 renders. The test passes if the average is no worse than the mean of the three checkpoints on face similarity and LPIPS. [Averaging script](eval/s2-averaging/average.py) · [Renderer](eval/s2-averaging/run.py) · [Scores](eval/s2-averaging/metrics.csv) · [Per-case scores](eval/s2-averaging/per-case.csv) · [Scoring script](eval/s2-averaging/score.py)

| Adapter | FID ↓ | LPIPS ↓ | Rendered face L1 ↓ | ArcFace vs input ↑ | Inner face vs input ↑ | Inner face vs target ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 800 | 59.27 | 0.3015 | **0.3614** | 0.737 | 0.718 | 0.638 |
| Step 900 | 60.11 | 0.3044 | 0.3697 | 0.741 | 0.715 | 0.629 |
| Step 1,000 | **57.64** | 0.3020 | 0.3749 | **0.749** | **0.734** | **0.647** |
| Average | 58.60 | **0.3013** | 0.3779 | 0.746 | 0.723 | 0.638 |

Paired differences, average minus the mean of the three checkpoints, with 95% bootstrap intervals over the 20 pairs:

| Score | Mean difference | 95% interval | Pairs improved |
| --- | ---: | --- | ---: |
| Inner face vs input | +0.001 | −0.009 to +0.011 | 12 of 20 |
| Inner face vs target | +0.000 | −0.007 to +0.008 | 11 of 20 |
| ArcFace vs input | +0.003 | −0.004 to +0.011 | 12 of 20 |
| LPIPS | −0.001 | −0.006 to +0.002 | 10 of 20 |
| Rendered face L1 | +0.009 | −0.005 to +0.029 | 10 of 20 |

The average **passes**: all differences are within the noise, and six pairs checked by eye looked like the individual checkpoints, with the same robe and skirt errors. This is a weak test. Steps 900 and 1,000 differ from step 800 by only 2.8% and 4.5% in adapter weights, so averaging had little to change. We can use averaging on a final model, but should not expect it to raise quality.

![Six test pairs showing Face L1 steps 800, 900, 1,000, their average, and ground truth on distilled Klein](eval/s2-averaging/s2-comparison.jpg)

## 10. Memory and speed test for the face close-up

The planned next runs give the model a **close-up of the input face as image 3** and compare decoded faces at low noise. Before building them, we checked that both fit on the RTX 5060 Ti with 16 GB. On Windows, a full card can spill into system memory and slow down without failing, so we recorded peak memory and seconds per step as well as whether each run finished.

We trained the rank-16 LoRA for **10 steps** on 10 triplets from the female-only training set, at 768 × 1024 with no block swapping. The close-up is a crop around the detected face in the person image, resized to 256 × 256 or 512 × 512, and the caption gained "Image 3 is a close-up of her face." To measure the worst case, the decoded **Face L1 loss ran on every step** instead of only at low noise. [Data preparation](eval/s5-memory/prepare.py) · [Memory-logging trainer](eval/s5-memory/memtrain.py) · [Runner](eval/s5-memory/run.py) · [Results](eval/s5-memory/results.json)

| Close-up | Decoded face loss | Peak card memory | Peak reserved by PyTorch | Median seconds per step |
| --- | --- | ---: | ---: | ---: |
| None | Off | 10.4 GiB | 9.6 GiB | 14.6 |
| None | On | 13.1 GiB | 12.3 GiB | 15.6 |
| 256 | Off | 10.6 GiB | 9.8 GiB | 15.2 |
| 256 | On | 13.3 GiB | 12.4 GiB | 16.1 |
| 512 | Off | 10.4 GiB | 9.6 GiB | 17.0 |
| 512 | On | **13.6 GiB** | **12.8 GiB** | **18.0** |

Peak card memory is the whole card's use, read every two seconds, including about 0.7 GiB in use before the runs.

- **All six runs finished**, and the worst case left about 2 GiB free, so no part of the model needs to move to system memory.
- At these speeds, a **2,000-step run** takes about **8 hours** without a close-up, **8.5–9 hours** with 256, and **9.5–10 hours** with 512, before previews.
- The test says nothing about whether 256 or 512 gives a better face. The overfit test and Run 1 are meant to answer that.
- Limits: each run was short, and the planned LPIPS part of the face loss was not included. We expect it to add little memory, but have not measured it.

## 11. Robe test: garment photos and prompts

### Question and setup

Outputs often drape a **chador or robe** wrongly. We tested two cheap fixes: a **worn-style garment photo**, which shows the outfit as it sits on a body, and a **new short prompt** that says how the chador is draped. No training took place.

We rendered four cases on **distilled Klein** (4 steps, same seed within a case), once without an adapter and once with the Face L1 **step-800** adapter at strength 1.0: **28 renders** in total. Garment 039 has no separate worn photo, so `082-077-039` tests only the prompt. [Script](eval/s3-robes/run.py) · [Shared helpers](eval/s34_common.py) · [Prompts](eval/s3-robes/prompts.json)

The **old prompt** is the one the Face L1 adapter was trained on:

> Dress the woman in image 1 in the traditional outfit from image 2. Give the dress a slightly puffy silhouette from the waist down. Keep her hair fully covered with a hijab, her arms covered to the wrists, and her legs covered to the ankles. Preserve her face, pose, and background.

The **new prompts** name the parts of the outfit, state the headwear case, and describe the drape as it appears in the target. For example, for `018-042-042`:

> Dress the woman in image 1 in the outfit and pants from image 2 with a matching headscarf. Drape the long chador over her shoulder, down to the ankles. Keep her arms, chest, and legs modestly covered. Keep her face, pose, and background.

### Results

These are visual judgements. No score measures whether a chador is worn correctly.

| Comparison | Finding |
| --- | --- |
| Worn-style photo against flat photo | **Worse.** In `018-042-042`, three of four worn-photo renders copied the cream top of the person's own clothes into the new outfit. In `016-042-064`, the worn photo with the new prompt produced a very large floor-length cape. |
| New prompt against old, without adapter | **Better.** `016-042-064` gets the matching scarf, and `082-077-039` keeps the person's own scarf. |
| New prompt against old, with Face L1 | **Little difference**, probably because the adapter was trained on the old prompt. In `082-077-039`, the chador goes on the head with either prompt. |

With flat photos and new prompts, the model without the adapter was about right in **three of the four cases**. In `088-081-064` the chador trails lower than in the target.

**Decision:** the main runs use the **new short prompts** with **flat garment photos**. The drape sentence should match each target, because the same chador can sit on the head in one pair and on the shoulder in another.

**Limits:** three garments, one seed, and `016-042-064` is a training pair in the current split.

![Four robe cases on distilled Klein without an adapter: person, flat garment, four combinations of garment photo and prompt, and ground truth](eval/s3-robes/s3-distilled.jpg)

![The same four cases with the Face L1 step-800 adapter](eval/s3-robes/s3-face-l1.jpg)

## 12. Overfit test on four pairs

### Question and setup

Before a long run, we checked that the data and training setup can learn at all: trained on only **four pairs**, the model should be able to reproduce their targets. We used three women and one man from the training split, the **new short prompts**, rank 16, and the main loss only. Training used the base model, and renders used distilled Klein (4 steps, seed 42) unless stated.

| Run | Steps | Learning rate | Rendered |
| --- | ---: | --- | --- |
| First | 300 | `1e-4` falling to `1e-5`, 30 warm-up steps | at the end, on distilled and on base (50 steps) |
| Follow-up | 1,000 | constant `1e-4`, 30 warm-up steps | every 200 steps |

The planned pass rule was that each output face comes within **0.03** of its own target's inner-face similarity to the input. [First run](eval/s4-overfit/run.py) · [Base renders](eval/s4-overfit/render_base.py) · [Follow-up run](eval/s4-overfit/long.py) · [First scores](eval/s4-overfit/result-base.txt) · [Follow-up scores](eval/s4-overfit/result-long.txt)

### First run, 300 steps

| Pair | Target vs input | Distilled vs input | Base vs input | Distilled vs target | Base vs target |
| --- | ---: | ---: | ---: | ---: | ---: |
| `054-068-034` | 0.729 | 0.529 | 0.472 | 0.498 | 0.441 |
| `004-001-044` | 0.789 | 0.682 | 0.678 | 0.599 | 0.607 |
| `071-017-024` | 0.748 | 0.642 | 0.718 | 0.601 | 0.651 |
| `103-084-066` (man) | 0.904 | 0.849 | 0.897 | 0.776 | 0.806 |

The face rule **failed**: no pair passed on distilled and only the man passed on base. Since the base model did not copy the faces either, the distilled renderer was not the cause. Outfits, headwear, and poses were close to the targets by eye. The man's **baggy pants** came out straight, shaped like the pants in the input photo, on both models.

![Four overfit pairs after 300 steps: person, garment, distilled output, and ground truth](eval/s4-overfit/s4-comparison.jpg)

### Strength and longer training

Raising the adapter strength from 1.0 to **1.3 or 1.6** (three seeds each) did not make the pants baggy. [Strength sheet](eval/s4-overfit/s4-strength-pants.jpg)

Face similarity **to the target** across the longer run:

| Pair | 300 (first run) | 200 | 400 | 600 | 800 | 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `054-068-034` | 0.498 | 0.456 | 0.562 | 0.521 | 0.508 | 0.460 |
| `004-001-044` | 0.599 | 0.626 | 0.664 | 0.637 | 0.674 | 0.700 |
| `071-017-024` | 0.601 | 0.577 | 0.660 | 0.613 | 0.628 | 0.574 |
| `103-084-066` (man) | 0.776 | 0.778 | 0.789 | 0.794 | 0.799 | 0.798 |

- **Outfit shape was learned.** In `054-068-034` and `071-017-024`, the skirts were too narrow at steps 200 and 400 and flared like the targets from **step 600**, without any change to the prompt.
- **Faces did not become exact copies.** Only `004-001-044` rose steadily. By eye the faces look very close, with small differences such as skin tone.
- **The baggy pants stayed only partly learned**, somewhat wider at later steps but not gathered as in the target.

![The four pairs at each checkpoint of the longer run, with the input and ground truth](eval/s4-overfit/s4-long-full.jpg)

![Face crops at each checkpoint](eval/s4-overfit/s4-long-faces.jpg)

**Decision:** the data and training setup work, and no further overfit test is needed. An exact copy of the target is not the goal, since the model should keep the **input** face. Four repeated pairs say little about how many steps a full dataset needs.

## 13. Why we ran S1–S5 and what they changed

A main run takes a whole night, so we first used short tests to settle choices that would otherwise be guesses.

| Test | Why we ran it | Result | Effect on the main training |
| --- | --- | --- | --- |
| **S1** Distilled Klein (§8) | 50-step renders take 5–6 minutes per image, too slow for previews and full tests | Passed: LPIPS level with 50 steps, faces closer to the input | Previews and evaluation use **distilled Klein**. Training stays on the base model. |
| **S2** Checkpoint averaging (§9) | Scores jump between checkpoints, and picking the best one by score is unreliable | Passed: the average matched the mean of three checkpoints | The planned final model, the **average of steps 1,600, 1,800, and 2,000**, is safe. It is not expected to add quality. |
| **S3** Robes and prompts (§11) | Chadors and robes were often draped wrongly | New prompts with flat photos did better. Worn-style photos copied the person's own clothes. | **New short prompts** and **flat garment photos**. Headwear case and chador position are recorded per pair. |
| **S4** Overfit (§12) | A fault in data or settings would only show after a night of training | Outfits matched for the women; faces not exact copies | The main runs go ahead with **rank 16** and the planned settings. |
| **S5** Memory and speed (§10) | The face close-up and face loss might not fit on 16 GB | Passed: all fit, with about 2 GiB free at worst | The close-up runs are **feasible** without block swapping, at about 8–10 hours per run. |

### Women only

The main runs use **women's pairs only**, in training and testing. From the `mahalli-v1` split, this leaves **81 training pairs** (23 people, 45 garments) and **14 test pairs** (6 people, 12 garments); 43 training and 8 test pairs with men are removed. The man in the planned preview set, `145-103-089`, is dropped, leaving four preview pairs.

With only 6 test people, small score differences between runs will be hard to tell apart.
