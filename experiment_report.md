# Virtual try-on experiment report

**Updated 27 December 2026** · Workspace `D:\Milad\Training\FLUX2`

The project tests whether a local image-editing model can put a traditional outfit on a person while preserving the person’s face, pose, and background. On the shared **20-pair female-only test set**, Face L1 achieved the lowest LPIPS (**0.3032**, step 400), and the standard female-only run achieved the lowest FID (**56.51**, step 800). The ArcFace follow-up improved its held-out one-step identity loss, while face similarity on fully generated images peaked early and finished close to the frozen base.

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

The grids use the same case order and show the input, ground truth, frozen base, and ten checkpoints. At step 100, ArcFace preserves a smile and hairline closer to the input on `081-077-056`, where similarity rises from **0.419** with Face L1 to **0.777**. At step 400 on `076-021-050`, the generated eye and forehead appearance differs more from the input, and similarity falls from **0.695** to **0.218**. The full-body grids also show changes in garment silhouette, headgear, and pose.

| Run | Face grid | Full-body grid |
| --- | --- | --- |
| Standard female-only | [20 test pairs](eval/tryon-r16-768x1024-female/test-metrics/checkpoint-face-grid.png) | [20 test pairs](eval/tryon-r16-768x1024-female/test-metrics/checkpoint-full-body-grid.png) |
| Face L1 | [20 test pairs](eval/tryon-r16-768x1024-female-face-l1/test-metrics/checkpoint-face-grid.png) | [20 test pairs](eval/tryon-r16-768x1024-female-face-l1/test-metrics/checkpoint-full-body-grid.png) |
| Face L1 + ArcFace | [20 test pairs](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/checkpoint-face-grid.png) | [20 test pairs](eval/tryon-r16-768x1024-female-face-l1-arcface/test-metrics/checkpoint-full-body-grid.png) |
