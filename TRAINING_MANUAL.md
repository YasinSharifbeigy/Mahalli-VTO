# Virtual try-on training with FLUX.2 Klein Base 4B

The model receives a **person image, a garment image, and a text instruction**. This guide uses Musubi Tuner v0.3.6 on Windows with the RTX 5060 Ti, 16 GiB of VRAM, and 16 GB of system RAM. The target and both references use **768 × 1024 pixels (width × height)**.

The VAE encodes the three images and Qwen3 encodes the caption before training. The trainer reads those cached tensors and updates a rank-16 LoRA on the diffusion transformer (DiT). The LoRA is evaluated by generating a new latent from noise and decoding it to an image with the VAE.

## 1. Workspace and environment

Run these commands from `D:\Milad\Training\FLUX2`. The scripts use the project's virtual environment and model paths.

```powershell
Set-Location 'D:\Milad\Training\FLUX2'
$venvPython = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$env:PYTHONIOENCODING = 'utf-8'

& $venvPython -m pip check
& $venvPython -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), (x @ x)[0, 0].item())'
& $venvPython -m musubi_tuner.flux_2_train_network --help
```

The current environment uses Python 3.12, PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, and the editable Musubi checkout in `tools/musubi-tuner`. PyTorch's cu128 wheels supply the CUDA runtime. The commands use the installed NVIDIA driver and PyTorch's built-in attention, so a separate CUDA Toolkit and FlashAttention build are unnecessary.

If `Get-ExecutionPolicy` reports `Restricted`, run `Set-ExecutionPolicy -Scope Process RemoteSigned` in your training terminal. This allows these local scripts to run in that terminal session.

For a fresh environment, run the following before verification. Skip the clone if the v0.3.6 checkout is already there.

```powershell
Set-Location 'D:\Milad\Training\FLUX2'
git clone --branch v0.3.6 --depth 1 https://github.com/kohya-ss/musubi-tuner.git tools/musubi-tuner
py -3.12 -m venv .venv
$venvPython = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $venvPython -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128" "torchvision==0.26.0+cu128"
& $venvPython -m pip install -r requirements.txt
```

```text
FLUX2/
  .venv/
  requirements.txt
  tools/musubi-tuner/
  scripts/{prepare_data.py,cache.ps1,train.ps1,train_with_previews.py,evaluate.ps1}
  configs/{klein-4b-r16.toml,prompts2-test.json}
  data/
    dataset.json                        Source triplets
    prepared-768x1024-prompts3/
      images/{person,garment,target}/   Standardized PNGs
      {train,test}.jsonl                 Musubi manifests
      {train,test}-index.csv             Source paths, identity, garment flag, seed
      excluded-cross-split.csv          Triplets crossing the holdout
      train.toml                        Training and caching dataset config
      cache/train/                      Training latents and text embeddings
  models/
    flux-2-klein-base-4b.safetensors
    ae.safetensors
    text_encoder/
      model-00001-of-00002.safetensors
      model-00002-of-00002.safetensors
  runs/{smoke-prompts3,tryon-r16-768x1024-prompts3}/
  runs/tryon-r16-768x1024-prompts3/previews/{test-cases.json,base/,step00000100/,...}
  eval/<run-name>/test/
```

## 2. Audit, prepare, and split the data

The source photos are in `D:\Milad\TryOnData\ours-mahalli`. The input `data/dataset.json` is an array of rows with `target`, `person`, `garment`, and `caption`. Its 152 rows exclude the four `v2` outputs. Use the caption from each row for training and evaluation.

Person IDs 001–083 are women and use this base instruction.

> Dress the woman in image 1 in the traditional outfit from image 2. Keep her hair fully covered with a hijab, her arms covered to the wrists, and her legs covered to the ankles. Preserve her face, pose, and background.

For women’s garments, insert “Give the dress a slightly puffy silhouette from the waist down.” after the first sentence. Garment IDs 006, 007, 009, 017, 020, 033, 054, 055, 056, and 057 use the base instruction above.

Person IDs 084–108 are men and use this instruction.

> Dress the man in image 1 in the garment shown in image 2. Preserve the man's identity, face, pose, and background.

The manifest uses the corrected target filenames below. Both files match the person and garment IDs in their rows. When preparing the dataset, include those pairs in the visual audit. The preparation block also recognizes the previous names if you use an older copy of the manifest.

| Previous filename | Current filename |
| --- | --- |
| `059-106-081.png`, `101-106-081.png` | `101-107-081.png` |
| `011-003-003.png` | `011-006-003.png` |
| `012-003-004.png`, `012-006-004.png` | `012-006-056.png` |
| `013-003-005.png` | `013-006-005.png` |
| `014-003-012.png` | `014-006-012.png` |
| `015-003-033.png` | `015-006-033.png` |
| `101-052-025.png` | `059-052-025.png` |

Review the source images and targets for identity, pose, framing, and garment correspondence. In particular, `083-079-009.png`, `118-091-065.png`, and `150-105-084.png` have person and target images with different aspect ratios. Correct any mispaired images in the source manifest before splitting. If different person files show the same person, pass a JSON file to `--identity-aliases`. For example, `{"042": "012"}` groups files `042` and `012` under one identity. Use `--garment-aliases` for duplicate views of the same physical garment.

The corrected prompt experiment uses **129 train and 20 test triplets**. There are **43 training identities and 10 test identities**, with **71 training garments and 12 test garments**. The person and garment IDs are disjoint between splits. The split holds out 14 men's triplets and keeps 36 in training. Its saved captions predate a label correction, so 12 of those test captions and 25 of those training captions still use the women's instruction for persons 084–100. The test case list in `configs/prompts2-test.json` defines the held-out people and garments. Three triplets have just one held-out reference and go into `excluded-cross-split.csv`. The source manifest retains all 152 rows.

Five test cases are shown during training. Score the other fifteen separately if the previews are used for checkpoint selection. The first experiment's prepared data and metric CSVs are in their original run directories.

Most person and target images are already near 3:4. The script applies EXIF orientation, resizes without stretching, and pads to an exact 768 × 1024 canvas. White padding and transparency compositing preserve the full garment. Gray padding preserves the full frame for the person and target. Inspect some prepared images, especially the unusual ratios, to confirm the framing.

```powershell
& .\.venv\Scripts\python.exe .\scripts\prepare_data.py
```

`image_path` is the supervision target. `control_path_0` is the person and `control_path_1` is the garment. In this TOML, `resolution` sets the target dimensions and `control_resolution` sets the reference area limit. `no_resize_control = true` preserves the prepared reference dimensions at that limit. Every prepared target already has the same dimensions, so bucketing is disabled. `train.toml` points only to the training manifest. For a new caption set or preprocessing version, use `--output` to prepare a new directory. For a different holdout, pass its case list with `--test-plan`. Pass the prepared path to the caching and training scripts with `-PreparedDirectory`. The script refuses to overwrite a prepared directory. [Musubi dataset configuration](tools/musubi-tuner/docs/dataset_config.md)

### Shared split for future comparisons

The shared plan assigns whole person and garment IDs. A triplet goes to test when both IDs are held out and to training when both IDs are assigned to training. A triplet with one held-out ID goes into the exclusion list. The full prepared dataset has **125 train, 22 test, and 5 excluded** triplets. Its test set contains the **20 female-only test pairs** and two men's pairs. The existing female-only view matches the shared plan with **76 train, 20 test, and 4 excluded** triplets. [Shared test plan](configs/shared-test.json) · [Full train index](data/prepared-768x1024-shared/train-index.csv) · [Full test index](data/prepared-768x1024-shared/test-index.csv) · [Cross-split exclusions](data/prepared-768x1024-shared/excluded-cross-split.csv)

Use the female-only test index as the common list of cases and prompts when comparing full-data and female-only adapters. The earlier initial and `prompts3` adapters saw some of those pairs during training. Train those variants from the frozen base with the shared split before comparing them on all 20 pairs. The standard female-only and Face L1 adapters already used the matching female-only split. [Common test cases and prompts](data/prepared-768x1024-female/test-index.csv)

For future full-data runs, pass `data\prepared-768x1024-shared` to the caching and training scripts. For a new filtered or caption variant, pass the corresponding source manifest to `prepare_data.py` with `--test-plan configs/shared-test.json --split-reference data/dataset.json`. This applies the master person and garment assignments to the variant.

## 3. Model weights and tokenizer

The workspace uses the undistilled **Klein Base 4B** for training and evaluation. The four weight files total about **16.1 GB**. Allow at least **25 GB free** for weights, caches, checkpoints, and renders. The compatible public VAE comes from Comfy-Org's Klein release and loads in Musubi as `models/ae.safetensors`. [Klein weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/main) · [Qwen3 shards](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/main/text_encoder) · [Public VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/blob/main/split_files/vae/flux2-vae.safetensors)

The current workspace already contains these files. To reproduce the layout on another machine, run the following after installing the environment.

```powershell
$modelDir = Join-Path (Get-Location).Path 'models'
$hfCli = (Resolve-Path -LiteralPath '.\.venv\Scripts\hf.exe').Path
& $hfCli download 'black-forest-labs/FLUX.2-klein-base-4B' `
    'flux-2-klein-base-4b.safetensors' `
    'text_encoder/model-00001-of-00002.safetensors' `
    'text_encoder/model-00002-of-00002.safetensors' --local-dir $modelDir
if ($LASTEXITCODE -ne 0) { throw 'Klein download failed.' }

$vae = Join-Path $modelDir 'ae.safetensors'
if (-not (Test-Path -LiteralPath $vae)) {
    & $hfCli download 'Comfy-Org/Flux-2-Klein-4B' 'split_files/vae/flux2-vae.safetensors' `
        --revision '5b3abca5c0dc1ecd4eaf3340868d09063fc1c965' --local-dir $modelDir
    if ($LASTEXITCODE -ne 0) { throw 'VAE download failed.' }
    $download = Join-Path $modelDir 'split_files\vae\flux2-vae.safetensors'
    $expected = '868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3'
    if ((Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash -ne $expected) { throw 'VAE checksum mismatch.' }
    Move-Item -LiteralPath $download -Destination $vae
}

$env:HF_HUB_CACHE = Join-Path $modelDir '.cache\hub'
& $venvPython -c 'from transformers import Qwen2Tokenizer; Qwen2Tokenizer.from_pretrained("Qwen/Qwen3-4B")'
if ($LASTEXITCODE -ne 0) { throw 'Tokenizer download failed.' }
```

Keep both Qwen3 shards together. Musubi receives the first shard and discovers the second. The project scripts use the local tokenizer cache automatically.

## 4. Cache the training inputs

Run the cache jobs sequentially. The VAE job encodes the target and both references. The Qwen3 job writes caption embeddings. Musubi writes cache files per training item, including when items share a reference or caption. At training time the noise and timestep are sampled again on each visit.

Use float32 for the VAE to match Musubi's standalone evaluation path, and BF16 with batch size 1 for Qwen3. Run the frozen encoders in separate processes to limit GPU residency. Two cache workers limit RAM use while reading images.

```powershell
.\scripts\cache.ps1
```

With the default split, expect 129 latent files and 129 text files. Each latent file contains the target and two reference latents. For an interrupted job, use `-SkipExisting` with identical inputs. `-Stage Latents` and `-Stage Text` run either stage separately. Run the ordinary cache command to rebuild files after an interrupted write.

## 5. Train the LoRA

| Setting | First run | Why |
| --- | --- | --- |
| Base | `klein-base-4b` | Provides native multi-reference image editing at a model size that fits the training budget. |
| Placement | `networks.lora_flux_2` defaults | The 80 projections cover attention and feed-forward layers in both streams of the five double-stream blocks, plus the fused projections of all 20 single-stream blocks. This matches the layer coverage of the closest released Klein try-on adapter. The text stream is inside the DiT. Qwen3 stays frozen. |
| Rank and alpha | 16 and 16 | About 23.1M trainable parameters with unit alpha-to-rank scaling. This is half the rank of the released Klein try-on adapter and a starting capacity for 129 training examples. |
| Batch, accumulation, repeats | 1, 1, 1 | Fits the token load of three images and gives each triplet one visit per dataset pass. One batch is one optimizer step. |
| Compute and base weights | BF16 compute, scaled FP8 frozen DiT, BF16 adapter exports | BF16 preserves exponent range. Scaled FP8 reduces frozen-weight residency. Saving the small adapter in BF16 keeps its precision independent of the base model's storage format. |
| Attention and activations | SDPA and gradient checkpointing | SDPA works with the installed PyTorch wheel. Checkpointing recomputes activations in backward to lower peak memory. |
| Offloading and training loader | Zero swapped blocks, zero extra loader workers | The synthetic step fit with this memory strategy. It avoids PCIe transfers and limits process overhead on a machine with 16 GB of RAM. |
| Loss and timesteps | Latent velocity MSE, `flux2_shift`, `weighting_scheme none` | The target flow velocity is `noise - clean target latent`. The controls and caption condition the prediction. Musubi's FLUX.2 timestep shift is used with equal loss weighting. |
| Optimizer | AdamW, weight decay 0.01, gradient norm cap 1.0 | Standard AdamW is practical at 23.1M trainable parameters. Decoupled weight decay provides mild regularization. Clipping limits occasional large updates. |
| Learning rate | `1e-4`, 50-step linear warm-up, then constant | `1e-4` has precedent in both Klein edit training and the released try-on adapter. Warm-up eases initial updates. Validate the rate on the held-out people. |
| Budget and seed | 1,000 optimizer steps, save every 100, seed 42 | About 7.8 passes over 129 triplets. Checkpoints and their matching test previews show how the edit changes across training. |

The loss acts on the target latent grid, which is **48 × 64**, or **3,072 image tokens per image**. Each reference adds another 3,072 input tokens at the selected size. Decoded image fidelity is evaluated separately. A pixel or perceptual training loss would require decoding during training and would change both the objective and memory budget.

The synthetic benchmark measured **9.46 GiB peak PyTorch-reserved VRAM** at this shape and rank using AdamW8bit. A one-update smoke test with the actual Klein weights and standard AdamW ran in **15.3 seconds** with zero swapped blocks. At that rate, 600 updates take about **2 h 33 min**, and 1,000 take about **4 h 15 min**, excluding startup, caching, and evaluation. Windows display use can raise the device-wide reading above the benchmark's PyTorch figure.

[Musubi FLUX.2 recipe](tools/musubi-tuner/docs/flux_2.md) · [BFL edit training example](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora#train-an-edit-lora) · [Released Klein try-on adapter](https://huggingface.co/xocialize/tryon-FLUX.2-klein-4B-lora)

### Smoke run and full run

Training settings are in `configs/klein-4b-r16.toml`. The training script copies that file and records its argument list in each run directory. Monitor GPU use in another terminal with `nvidia-smi -l 2`.

```powershell
.\scripts\train.ps1 -Smoke
```

Check that training finds all 129 rows, creates 80 LoRA modules, reports a finite loss, and saves the smoke adapter. The smoke run uses 10 steps and a five-step warm-up. If it runs out of GPU memory, retry with a fresh run name and `-BlocksToSwap 4`. Use the successful swap setting for the full run. Watch system RAM when swapping.

```powershell
.\scripts\train.ps1
```

Before attaching the LoRA, the trainer renders **five base-model comparisons** in `runs/tryon-r16-768x1024-prompts3/previews/base`. At steps **100, 200, …, 1,000**, it saves the LoRA and renders the same five cases with the trained weights. The cases are selected at random with seed 42 and recorded in `previews/test-cases.json`. Each case uses the same prompt, reference images, and inference seed across previews. The panels show the model output on the left and **Ground truth** on the right.

The trainer pauses optimizer updates for the previews. At **50 denoising steps** per image, budget roughly **25–30 minutes** for the base preview and for each preview checkpoint. For a faster look, start a run with `-PreviewDenoiseSteps 20`. The same sampling budget applies to the base and LoRA previews. The trainer encodes the preview captions before it loads the DiT and moves the VAE to the GPU when rendering.

Checkpoints have names such as `tryon-r16-768x1024-prompts3-step00000600.safetensors`. The final adapter is `tryon-r16-768x1024-prompts3.safetensors`. The `*-state` directories contain optimizer and scheduler state. These are saved after the previews for that checkpoint. Musubi v0.3.6 restores that state and starts its local step counter at zero. To add 400 updates after the 600-step state, use a fresh run name and pass the number of additional updates.

```powershell
.\scripts\train.ps1 -RunName tryon-resumed -MaxSteps 400 `
    -ResumeState '.\runs\tryon-r16-768x1024-prompts3\tryon-r16-768x1024-prompts3-step00000600-state'
```

Track the original and resumed step counts together. The sample order can differ after restarting.

## 6. Review previews and run the test evaluation

Use the prepared person and garment in training order. `--no_resize_control` keeps both at 768 × 1024. The inference CLI takes **height then width**, so pass `--image_size 1024 768`. Match the prompt, references, noise seed, precision, sampler, and number of steps across runs. **50 denoising steps and CFG 4.0** are Musubi's recommended starting settings for the undistilled Klein Base 4B. Use LoRA strength 1.0 for checkpoint selection.

The evaluation script calls Musubi's single-prompt entry point per case, which applies the adapter once in v0.3.6. The model reloads per case. Evaluation reads the prepared dataset associated with the run and skips cases that already have a PNG. A 50-step render can take about five to six minutes at this size on the RTX 5060 Ti. If inference hits a GPU memory limit, retry with `-BlocksToSwap 4`.

### Select a checkpoint from previews

Review the paired comparisons in the base and step preview folders, and use `test-index.csv` to find each case's source references. Score each criterion **0** for a clear failure, **1** for a visible error, or **2** for good fidelity.

| Criterion | Inspect |
| --- | --- |
| Garment fidelity | Type, color, pattern, logos, neckline, sleeves, and plausible fit. |
| Person preservation | Face, identity, body proportions, visible hands, and pose. |
| Edit localization | Background, unaffected clothing, clean boundaries, and absence of obvious artifacts. |

Record per-case scores, means, and severe failure counts. Favor garment fidelity among checkpoints that preserve identity and background comparably. Prefer the earlier checkpoint when results are similar. Write down the selected checkpoint and the inference settings before generating test outputs.

### Run the final test

Compare the base with the selected adapter on all 20 test cases. Enter the step number you selected from the previews.

```powershell
$chosenStep = [int](Read-Host 'Enter the checkpoint step selected from the previews')
.\scripts\evaluate.ps1 -Split test -Steps $chosenStep
```

Results are saved below `eval/tryon-r16-768x1024-prompts3/test`. Report the checkpoint, triplet and person counts, and the base and LoRA scores on the same cases. Score the 15 cases outside `previews/test-cases.json` separately for an assessment independent of checkpoint selection. All 20 test cases have both a held-out person and a held-out garment.

### Optional paired LPIPS

Compare each render with its prepared ground truth using the same 768 × 1024 RGB pixels. Lower LPIPS means more perceptual similarity to that target. Use this alongside the visual scores because a global metric can miss a failed garment edit. FID is too sample-sensitive to drive a decision at this dataset size. [LPIPS implementation](https://github.com/richzhang/PerceptualSimilarity) · [FID sample-size study](https://openaccess.thecvf.com/content_CVPR_2020/html/Chong_Effectively_Unbiased_FID_and_Inception_Score_and_Where_to_Find_Them_CVPR_2020_paper.html)

```powershell
& $venvPython -m pip install 'lpips==0.1.4'
if ($LASTEXITCODE -ne 0) { throw 'LPIPS installation failed.' }

@'
import csv
import json
import sys
from pathlib import Path
from statistics import mean

import lpips
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

run_name, split, *tags = sys.argv[1:]
invocation = json.loads((Path("runs") / run_name / "invocation.json").read_text(encoding="utf-8-sig"))
prepared = Path(invocation["prepared_directory"])
with (prepared / f"{split}-index.csv").open(encoding="utf-8") as handle:
    cases = list(csv.DictReader(handle))

device = "cuda" if torch.cuda.is_available() else "cpu"
metric = lpips.LPIPS(net="alex").to(device).eval()

def image_tensor(path):
    with Image.open(path) as image:
        if image.size != (768, 1024):
            raise ValueError(f"Unexpected size {image.size}: {path}")
        return (to_tensor(image.convert("RGB")).unsqueeze(0) * 2 - 1).to(device)

with torch.inference_mode():
    for tag in tags:
        scores = []
        for case in cases:
            folder = Path("eval") / run_name / split / tag / case["case_id"]
            outputs = list(folder.glob("*.png"))
            if len(outputs) != 1:
                raise ValueError(f"Expected one PNG in {folder}")
            scores.append(metric(image_tensor(outputs[0]), image_tensor(case["image_path"])).item())
        print(f"{tag}: mean LPIPS {mean(scores):.4f} over {len(scores)} cases")
'@ | & $venvPython - tryon-r16-768x1024-prompts3 test base "step$chosenStep"
```

The first LPIPS run downloads AlexNet feature weights from the PyTorch model host. Run it after inference and use it as a secondary measure.

## 7. Female-only training with decoded face L1

The face-L1 trainer reuses the 768 × 1024 female split and its latent and text caches. YuNet runs once on the CPU and records a padded square around the face in each prepared training target. The crop file contains coordinates and target-image checksums. The training launcher saves a copy of that file in the run directory.

```powershell
& .\.venv\Scripts\python.exe .\scripts\prepare_face_crops.py
```

The trainer keeps the usual full-image flow loss. When the sampled noise fraction is at most 0.5, it estimates the clean target latent, decodes it, and compares the same RGB crop in the prediction and ground truth with mean L1. The default face-loss coefficient is 0.05. The frozen BF16 VAE decoder uses gradient checkpointing, and face detection stays outside the optimizer loop. A target with a missing detection uses the flow loss for that example.

```powershell
.\scripts\train.ps1 -FaceCrops 'data\prepared-768x1024-female\face-crops.json' -MaxSteps 500
```

This command uses a new run name, `tryon-r16-768x1024-female-face-l1`, renders base previews, and saves checkpoint previews every 100 updates. Use `-FaceLossWeight` and `-FaceMaxNoise` to adjust the auxiliary loss. To check the decoder gradient path and checkpoint saving before a full run, add `-Smoke -MaxSteps 2` to the command in place of `-MaxSteps 500`. Smoke mode skips previews and applies the face loss across the sampled noise range by default.

### Face L1 plus ArcFace

The ArcFace experiment uses the shared female-only `prompts3` split with **76 training triplets and 20 held-out pairs**. It starts a fresh rank-16 LoRA. The two face losses share one checkpointed BF16 VAE decode. At noise fractions up to **0.5**, training adds **0.05 × RGB L1** and **0.01 × ArcFace cosine distance** to the flow loss. YuNet supplies five landmarks on each training target. The trainer applies that fixed similarity transform to the decoded image and backpropagates through the frozen ArcFace model. [Shared split](configs/shared-test.json) · [ArcFace R50 model card and research-use terms](https://huggingface.co/py-feat/arcface_r50)

Run the preparation command when the training crops or ArcFace weights change. It writes the alignments, embeddings, and input hashes to `arcface-targets.safetensors` beside the prepared training manifest.

```powershell
& .\.venv\Scripts\python.exe .\scripts\prepare_arcface_targets.py
```

Train for 1,000 updates with the cached targets.

```powershell
.\scripts\train.ps1 -ArcFaceWeights 'models\arcface-r50.safetensors' `
    -ArcFaceTargets 'data\prepared-768x1024-female\arcface-targets.safetensors' `
    -MaxSteps 1000
```

The default run is `runs/tryon-r16-768x1024-female-face-l1-arcface`. It saves both face terms and the combined loss per optimizer update in `face-loss.csv`, together with the noise fraction and active-loss flags. To run the two-update smoke test, replace `-MaxSteps 1000` with `-Smoke -MaxSteps 2`.

## 8. Score the two female-only training stages

`evaluate_female_checkpoints.py` scores the frozen base and all ten checkpoints on the five saved preview pairs. It reads the resume source to label the second stage’s local steps 100–500 as cumulative steps 600–1,000. It checks matching preview settings, verifies the ground-truth panels, and uses the common frozen-base output for both stages.

```powershell
& .\.venv\Scripts\python.exe -m pip install 'lpips==0.1.4' 'pytorch-fid==0.3.0'
& .\.venv\Scripts\python.exe .\scripts\evaluate_female_checkpoints.py
```

The script uses CPU by default. Pass `--device cuda` to use the GPU or `--check-only` to validate the input files before loading the metrics. The metrics use LPIPS-Alex on corresponding generated and target images and Inception FID at 2,048 features. The two CSVs under `eval/tryon-r16-768x1024-female/checkpoint-metrics` include per-case LPIPS and checkpoint deltas against the base and step 500. These scores describe the five preview pairs. [FID sample-size study](https://arxiv.org/abs/1911.07023)

### Full 20-pair test

`--split test` reads every row of `data/prepared-768x1024-female/test-index.csv`. It renders a common base and the selected checkpoints at 768 × 1024 with 50 denoising steps and CFG 4.0, using the test captions and seeds. Each completed image is saved under `eval/tryon-r16-768x1024-female/test-metrics/renders`. Rerun the same command to continue after an interruption.

```powershell
& .\.venv\Scripts\python.exe .\scripts\evaluate_female_checkpoints.py --split test
```

The base plus all ten checkpoints require 220 renders. For a smaller comparison between the two completed stages and the base, pass `--steps 500 1000`. That renders 60 images. A selected comparison writes its CSVs in a step-labeled subfolder and shares the same render cache as the full comparison. `--check-only` reports how many renders remain.
