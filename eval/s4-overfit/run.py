"""S4: overfit four training pairs for 300 steps with the Run 0 kind of setup (new prompts, falling learning rate).

Run from D:\\Milad\\Training\\FLUX2:  .\\.venv\\Scripts\\python.exe eval\\s4-overfit\\run.py
Add --check to prepare and validate the inputs without using the GPU. About 1.5 hours in total.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from s34_common import DATA, ENV, M, R, TEXT_ENCODER, find, prepare, render, sheet

COVER = " Keep her arms, chest, and legs modestly covered. Keep her face, pose, and background."
# target: new prompt
CASES = {
    "054-068-034": "Dress the woman in image 1 in the outfit and headwear from image 2. Make the skirt slightly puffy." + COVER,
    "004-001-044": "Dress the woman in image 1 in the outfit and pants from image 2 with a matching headscarf. "
                   "Drape the long chador over her head, down to the ankles." + COVER,
    "071-017-024": "Dress the woman in image 1 in the outfit from image 2 with a matching headscarf. "
                   "Make the skirt slightly puffy." + COVER,
    "103-084-066": "Dress the man in image 1 in the outfit and pants from image 2. Keep his hair, face, pose, and background.",
}
STEPS, SEED, NAME = 300, 42, "s4-overfit"
ADAPTER = HERE / "run" / f"{NAME}.safetensors"

split = json.loads(Path("D:/Milad/TryOnData/mahalli-v1/split.json").read_text(encoding="utf-8-sig"))
train_targets = {Path(t).stem for t in split["train"]["targets"]}
assert set(CASES) <= train_targets, f"not training pairs: {set(CASES) - train_targets}"
pairs = {}
for case, prompt in CASES.items():
    _, person, garment = case.split("-")
    pairs[case] = dict(prompt=prompt, person=prepare(find(DATA / "persons", person), "person", HERE),
                       garment=prepare(find(DATA / "garments", garment), "garment", HERE),
                       target=prepare(find(DATA / "targets", case), "target", HERE))
(HERE / "train.jsonl").write_text("".join(json.dumps(
    {"image_path": p["target"].as_posix(), "control_path_0": p["person"].as_posix(),
     "control_path_1": p["garment"].as_posix(), "caption": p["prompt"]}) + "\n" for p in pairs.values()), encoding="utf-8")
(HERE / "train.toml").write_text(f'''[[datasets]]
image_jsonl_file = "{(HERE / "train.jsonl").as_posix()}"
cache_directory = "{(HERE / "cache").as_posix()}"
control_resolution = [768, 1024]
no_resize_control = true

[general]
resolution = [768, 1024]
batch_size = 1
num_repeats = 1
enable_bucket = false
''', encoding="utf-8")
config = (R / "configs/klein-4b-r16.toml").read_text(encoding="utf-8-sig")
for old, new in (('lr_scheduler = "constant_with_warmup"', 'lr_scheduler = "cosine_with_min_lr"\nlr_scheduler_min_lr_ratio = 0.1'),
                 ("lr_warmup_steps = 50", "lr_warmup_steps = 30"), ("max_train_steps = 1000", f"max_train_steps = {STEPS}"),
                 ("save_every_n_steps = 100", f"save_every_n_steps = {STEPS}"), ("save_state = true", "save_state = false")):
    assert config.count(old) == 1, old
    config = config.replace(old, new)
(HERE / "config.toml").write_text(config, encoding="utf-8")
for file in (M / "flux-2-klein-base-4b.safetensors", M / "flux-2-klein-4b.safetensors", M / "ae.safetensors", TEXT_ENCODER):
    assert file.is_file(), file
if "--check" in sys.argv:
    sys.exit("Check passed. Nothing trained.")


def python(*args):
    if subprocess.run([sys.executable, *map(str, args)], cwd=R, env=ENV, stdin=subprocess.DEVNULL).returncode:
        sys.exit(f"Step failed: {args[0:2]}")


if ADAPTER.is_file():
    print("Adapter already trained, going on to the renders:", ADAPTER)
else:
    shutil.rmtree(HERE / "cache", ignore_errors=True)
    shared = ["--model_version", "klein-base-4b", "--dataset_config", HERE / "train.toml", "--device", "cuda", "--num_workers", "2"]
    python("-m", "musubi_tuner.flux_2_cache_latents", "--vae", M / "ae.safetensors", "--vae_dtype", "float32", *shared)
    python("-m", "musubi_tuner.flux_2_cache_text_encoder_outputs", "--text_encoder", TEXT_ENCODER, "--batch_size", "1", *shared)
    python("-m", "accelerate.commands.launch", "--num_machines", "1", "--num_processes", "1", "--num_cpu_threads_per_process", "1",
           "--mixed_precision", "bf16", "--dynamo_backend", "no", "-m", "musubi_tuner.flux_2_train_network",
           "--config_file", HERE / "config.toml", "--dit", M / "flux-2-klein-base-4b.safetensors", "--vae", M / "ae.safetensors",
           "--text_encoder", TEXT_ENCODER, "--dataset_config", HERE / "train.toml",
           "--output_dir", HERE / "run", "--output_name", NAME)
    assert ADAPTER.is_file(), ADAPTER

print("Rendering the four pairs on distilled Klein.")
for case, p in pairs.items():
    render(HERE / "renders" / f"{case}.png", [p["person"], p["garment"]], p["prompt"], SEED, ADAPTER)

# Face check: each face must come within 0.03 of its own target's similarity to the input photo.
import numpy as np

helpers = {}
text = (R / "eval/s1-distilled-klein/face_score_helpers.py").read_text(encoding="utf-8")
exec(text.split("O=Path")[0], helpers)
exec("def load" + text.split("def load", 1)[1], helpers)


def face(path):
    image = helpers["load"](path)
    points = helpers["lm"](image)
    return None if points is None else helpers["emb"](image, points, True)


lines, passed = [f"{'case':<14}{'output':>8}{'target':>8}{'gap':>8}  face"], 0
for case, p in pairs.items():
    source, output, target = face(p["person"]), face(HERE / "renders" / f"{case}.png"), face(p["target"])
    if output is None:
        lines.append(f"{case:<14}  no face found  FAIL")
        continue
    a, b = float(np.dot(source, output)), float(np.dot(source, target))
    ok = a >= b - 0.03
    passed += ok
    lines.append(f"{case:<14}{a:8.3f}{b:8.3f}{a - b:+8.3f}  {'PASS' if ok else 'FAIL'}")
lines.append(f"Faces passed: {passed} of {len(pairs)}. Then check by eye that the outfits match the targets.")
(HERE / "result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
sheet(HERE / "s4-comparison.jpg", [[(f"{c} person", p["person"]), ("garment", p["garment"]),
                                    ("output", HERE / "renders" / f"{c}.png"), ("target", p["target"])] for c, p in pairs.items()])
print("done")
