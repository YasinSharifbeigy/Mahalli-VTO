"""S4 follow-up. Part 1: does a stronger S4 adapter give baggy pants? Part 2: the same four pairs for 1,000 steps
at a constant learning rate, rendered every 200 steps.

Run from D:\\Milad\\Training\\FLUX2:  .\\.venv\\Scripts\\python.exe eval\\s4-overfit\\long.py
  --check           validate the inputs without using the GPU
  --strength-only   run part 1 only (about 6 minutes; the whole script takes about 4.5 hours)
Do not stop part 2 half way: it cannot be resumed.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from s34_common import ENV, M, R, TEXT_ENCODER, sheet

STEPS, EVERY, NAME, PANTS = 1000, 200, "s4-long", "103-084-066"
CHECKPOINTS = list(range(EVERY, STEPS + 1, EVERY))
S4_ADAPTER = HERE / "run/s4-overfit.safetensors"
OUT = HERE / "long"
rows = {Path(r["image_path"]).stem: r for r in map(json.loads, (HERE / "train.jsonl").read_text(encoding="utf-8").splitlines())}


def adapter(step):
    return OUT / "run" / f"{NAME}-step{step:08d}.safetensors"


def render(destination, row, lora, strength, seed):
    """One image with distilled Klein (4 steps). Existing images are kept."""
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with TemporaryDirectory(prefix=".r-", dir=destination.parent) as tmp:
        command = [sys.executable, "-m", "musubi_tuner.flux_2_generate_image", "--model_version", "klein-4b",
                   "--dit", M / "flux-2-klein-4b.safetensors", "--vae", M / "ae.safetensors", "--text_encoder", TEXT_ENCODER,
                   "--device", "cuda", "--attn_mode", "sdpa", "--fp8_scaled", "--no_resize_control", "--output_type", "images",
                   "--image_size", "1024", "768", "--infer_steps", "4",
                   "--control_image_path", row["control_path_0"], row["control_path_1"], "--prompt", row["caption"],
                   "--seed", seed, "--save_path", tmp, "--lora_weight", lora, "--lora_multiplier", strength]
        done = subprocess.run([str(c) for c in command], cwd=R, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
        images = list(Path(tmp).glob("*.png"))
        if done.returncode or len(images) != 1:
            print(done.stdout[-3000:])
            sys.exit(f"Render failed for {destination}")
        images[0].replace(destination)
    print(f"  {destination.parent.name}/{destination.name}  {time.time() - start:.0f}s", flush=True)


def crop(source, box, name):
    destination = OUT / "crops" / f"{name}.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image.convert("RGB").crop(box).save(destination)
    return destination


config = (R / "configs/klein-4b-r16.toml").read_text(encoding="utf-8-sig")
for old, new in (("lr_warmup_steps = 50", "lr_warmup_steps = 30"), ("max_train_steps = 1000", f"max_train_steps = {STEPS}"),
                 ("save_every_n_steps = 100", f"save_every_n_steps = {EVERY}"), ("save_state = true", "save_state = false")):
    assert config.count(old) == 1, old
    config = config.replace(old, new)
assert 'lr_scheduler = "constant_with_warmup"' in config and "learning_rate = 0.0001" in config
for file in (S4_ADAPTER, HERE / "train.toml", M / "flux-2-klein-base-4b.safetensors", M / "flux-2-klein-4b.safetensors",
             M / "ae.safetensors", TEXT_ENCODER, R / "eval/s1-distilled-klein/face_score_helpers.py",
             *(Path(r[k]) for r in rows.values() for k in ("image_path", "control_path_0", "control_path_1"))):
    assert file.is_file(), file
assert len(list((HERE / "cache").glob("*.safetensors"))) == 8, "the S4 cache is missing: run eval/s4-overfit/run.py first"
if "--check" in sys.argv:
    sys.exit("Check passed. Nothing rendered or trained.")

# Part 1: strength of the existing 300-step adapter on the baggy-pants pair.
print("Part 1: strength check", flush=True)
row, strengths, seeds = rows[PANTS], (1.0, 1.3, 1.6), (42, 43, 44)
legs = (150, 500, 618, 1010)  # lower body in a 768x1024 image
for strength in strengths:
    for seed in seeds:
        render(OUT / "strength" / f"x{strength}-seed{seed}.png", row, S4_ADAPTER, strength, seed)
sheet(HERE / "s4-strength-pants.jpg", [
    [(f"strength {s}, seed {seed}", crop(OUT / "strength" / f"x{s}-seed{seed}.png", legs, f"x{s}-{seed}")) for seed in seeds]
    + [("target", crop(row["image_path"], legs, "pants-target"))] for s in strengths], width=360, height=392)
sheet(HERE / "s4-strength-full.jpg", [
    [(f"strength {s}, seed {seed}", OUT / "strength" / f"x{s}-seed{seed}.png") for seed in seeds] + [("target", row["image_path"])]
    for s in strengths])
if "--strength-only" in sys.argv:
    sys.exit("Part 1 done.")

# Part 2: 1,000 steps at a constant learning rate.
if adapter(STEPS).is_file():
    print("Already trained, going on to the renders.")
else:
    assert not list((OUT / "run").glob("*.safetensors")), f"an unfinished run is in {OUT / 'run'}: move it away first"
    OUT.mkdir(exist_ok=True)
    (OUT / "config.toml").write_text(config, encoding="utf-8")
    print("Part 2: training, about 4 hours", flush=True)
    command = [sys.executable, "-m", "accelerate.commands.launch", "--num_machines", "1", "--num_processes", "1",
               "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16", "--dynamo_backend", "no",
               "-m", "musubi_tuner.flux_2_train_network", "--config_file", OUT / "config.toml",
               "--dit", M / "flux-2-klein-base-4b.safetensors", "--vae", M / "ae.safetensors", "--text_encoder", TEXT_ENCODER,
               "--dataset_config", HERE / "train.toml", "--output_dir", OUT / "run", "--output_name", NAME]
    if subprocess.run([str(c) for c in command], cwd=R, env=ENV, stdin=subprocess.DEVNULL).returncode:
        sys.exit("Training failed.")
for step in CHECKPOINTS:
    assert adapter(step).is_file(), adapter(step)

print("Rendering each checkpoint", flush=True)
for step in CHECKPOINTS:
    for case, row in rows.items():
        render(OUT / f"step{step:04d}" / f"{case}.png", row, adapter(step), 1.0, 42)

helpers = {}
text = (R / "eval/s1-distilled-klein/face_score_helpers.py").read_text(encoding="utf-8")
exec(text.split("O=Path")[0], helpers)
exec("def load" + text.split("def load", 1)[1], helpers)


def face(path):
    image = helpers["load"](path)
    points = helpers["lm"](image)
    return None if points is None else helpers["emb"](image, points, True)


def sim(a, b):
    return float("nan") if a is None or b is None else float(np.dot(a, b))


columns = [("S4, 300", lambda c: HERE / "renders" / f"{c}.png")] + [
    (f"step {s}", lambda c, s=s: OUT / f"step{s:04d}" / f"{c}.png") for s in CHECKPOINTS]
lines = [f"{'case':<14}{'model':<10}{'vs input':>9}{'vs target':>10}{'target vs input':>17}"]
full, faces, pants = [], [], []
for case, row in rows.items():
    source, target = face(row["control_path_0"]), face(row["image_path"])
    for label, path in columns:
        output = face(path(case))
        lines.append(f"{case:<14}{label:<10}{sim(source, output):9.3f}{sim(target, output):10.3f}{sim(source, target):17.3f}")
    entries = [("input", row["control_path_0"])] + [(label, path(case)) for label, path in columns] + [("target", row["image_path"])]
    full.append([(f"{case} {label}", path) for label, path in entries])
    points = helpers["lm"](helpers["load"](row["image_path"]))
    cx, cy = points.mean(axis=0)
    half = 2 * float(np.linalg.norm(points[0] - points[1]))
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    faces.append([(f"{case} {label}", crop(path, box, f"face-{case}-{i}")) for i, (label, path) in enumerate(entries)])
    if case == PANTS:
        pants = [[(label, crop(path, legs, f"pants-{i}")) for i, (label, path) in enumerate(entries)]]
(HERE / "result-long.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
sheet(HERE / "s4-long-full.jpg", full, width=300, height=400)
sheet(HERE / "s4-long-faces.jpg", faces, width=256, height=256)
sheet(HERE / "s4-long-pants.jpg", pants, width=360, height=392)
print("done")
