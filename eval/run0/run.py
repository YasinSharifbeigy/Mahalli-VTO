"""Run 0: the new baseline. Women only, new short prompts, outfit swaps, falling learning rate, 2,000 steps.

Run from D:\\Milad\\Training\\FLUX2:  .\\.venv\\Scripts\\python.exe eval\\run0\\run.py
  --check   build the dataset files and print what will happen, without using the GPU
The script can be restarted: finished stages and images are skipped. Training itself cannot continue half way
(if it stops, move eval\\run0\\lora away and start again). About 10 hours in total.
"""
import csv
import itertools
import json
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from s34_common import DATA, ENV, M, R, TEXT_ENCODER, find, prepare, render, sheet

NAME, STEPS, EVERY, SEED = "run0", 2000, 200, 42
AVERAGED = (1600, 1800, 2000)
PREVIEWS = ["045-072-030", "056-055-040", "076-021-050", "082-077-039"]
SWAP_REPEATS = 4  # real pairs are repeated 4 times, so as many distinct swaps make 20% of the steps
LORA = HERE / "lora"


def build_prompt(garment, case, chador):
    """garment: entry of garments.json; case: photo | matching | own | none; chador: head | shoulder | none."""
    parts = ["outfit"] + (["pants"] if garment["pants"] else []) + (["headwear"] if case == "photo" else [])
    words = parts[0] if len(parts) == 1 else " and ".join(parts) if len(parts) == 2 else f"{parts[0]}, {parts[1]}, and {parts[2]}"
    text = f"Dress the woman in image 1 in the {words} from image 2"
    text += " with a matching headscarf." if case == "matching" else "."
    if garment["puffy"]:
        text += " Make the skirt slightly puffy."
    if chador != "none":
        size = {"short": "short ", "long": "long ", "full": "full-length "}.get(garment["wrap_bottom"], "")
        text += f" Drape the {size}chador over her {chador}."
    if garment["length"] != "full" and not garment["pants"]:
        text += " Keep the dress short, with pants below."
    text += " Keep her arms, chest, and legs modestly covered."
    return text + (" Keep her headwear, face, pose, and background." if case == "own" else " Keep her face, pose, and background.")


garments = {g["name"].split(".")[0]: g for g in json.loads((HERE / "garments.json").read_text(encoding="utf-8-sig"))}
split = json.loads(Path("D:/Milad/TryOnData/mahalli-v1/split.json").read_text(encoding="utf-8-sig"))
split_of = {Path(t).stem: part for part in ("train", "test") for t in split[part]["targets"]}
pairs = {}
with (HERE / "cases.csv").open(encoding="utf-8-sig", newline="") as file:
    for row in csv.DictReader(file):
        case_id = row["target"]
        _, person, garment = case_id.split("-")
        assert split_of[case_id] == row["split"], f"{case_id}: split differs from split.json"
        assert garments[garment]["gender"] == "female", case_id
        assert row["headwear_case"] in ("photo", "matching", "own", "none"), case_id
        assert row["chador_on"] in ("head", "shoulder", "none"), case_id
        pairs[case_id] = dict(split=row["split"], person_id=person, garment_id=garment, case=row["headwear_case"],
                              prompt=build_prompt(garments[garment], row["headwear_case"], row["chador_on"]))
women = {t for t in split_of if garments[t.split("-")[2]]["gender"] == "female"}
assert set(pairs) == women, f"cases.csv misses or adds pairs: {set(pairs) ^ women}"
train = sorted(c for c, p in pairs.items() if p["split"] == "train")
test = sorted(c for c, p in pairs.items() if p["split"] == "test")
assert set(PREVIEWS) <= set(test)

print(f"Preparing {len(train)} training and {len(test)} test pairs.", flush=True)
for case_id, p in pairs.items():
    p["person"] = prepare(find(DATA / "persons", p["person_id"]), "person", HERE)
    p["garment"] = prepare(find(DATA / "garments", p["garment_id"]), "garment", HERE)
    p["target"] = prepare(find(DATA / "targets", case_id), "target", HERE)

# Outfit swaps: a training target of the same person in another outfit becomes the input.
rng = random.Random(SEED)
by_person = defaultdict(list)
for case_id in train:
    by_person[pairs[case_id]["person_id"]].append(case_id)
options = []
for person in sorted(by_person):
    found = [(a, b) for a, b in itertools.permutations(by_person[person], 2) if pairs[b]["case"] != "own"]
    rng.shuffle(found)
    if found:
        options.append(found)
swaps = []
while len(swaps) < len(train) and any(options):
    for found in options:
        if found and len(swaps) < len(train):
            swaps.append(found.pop())


def row(image, person, garment, caption):
    return json.dumps({"image_path": image.as_posix(), "control_path_0": person.as_posix(),
                       "control_path_1": garment.as_posix(), "caption": caption})


swap_dir = HERE / "images/swap"
swap_dir.mkdir(parents=True, exist_ok=True)
swap_rows = []
for source, goal in swaps:
    image = swap_dir / f"{goal}_from_{source}.png"  # the cache is keyed by file name, so it must be unique
    shutil.copyfile(pairs[goal]["target"], image)
    swap_rows.append(row(image, pairs[source]["target"], pairs[goal]["garment"], pairs[goal]["prompt"]))
real_rows = [row(pairs[c]["target"], pairs[c]["person"], pairs[c]["garment"], pairs[c]["prompt"]) for c in train]
(HERE / "real.jsonl").write_text("\n".join(real_rows) + "\n", encoding="utf-8")
(HERE / "swaps.jsonl").write_text("\n".join(swap_rows) + "\n", encoding="utf-8")
dataset = "".join(f'''[[datasets]]
image_jsonl_file = "{(HERE / (name + ".jsonl")).as_posix()}"
cache_directory = "{(HERE / "cache" / name).as_posix()}"
control_resolution = [768, 1024]
no_resize_control = true
num_repeats = {repeats}

''' for name, repeats in (("real", SWAP_REPEATS), ("swaps", 1)))
(HERE / "train.toml").write_text(dataset + "[general]\nresolution = [768, 1024]\nbatch_size = 1\nenable_bucket = false\n", encoding="utf-8")
(HERE / "prompts.txt").write_text("".join(f"{c}: {p['prompt']}\n" for c, p in sorted(pairs.items())), encoding="utf-8")

config = (R / "configs/klein-4b-r16.toml").read_text(encoding="utf-8-sig")
for old, new in (('lr_scheduler = "constant_with_warmup"', 'lr_scheduler = "cosine_with_min_lr"\nlr_scheduler_min_lr_ratio = 0.1'),
                 ("lr_warmup_steps = 50", "lr_warmup_steps = 100"), ("max_train_steps = 1000", f"max_train_steps = {STEPS}"),
                 ("save_every_n_steps = 100", f"save_every_n_steps = {EVERY}")):
    assert config.count(old) == 1, old
    config = config.replace(old, new)
(HERE / "config.toml").write_text(config, encoding="utf-8")
for file in (M / "flux-2-klein-base-4b.safetensors", M / "flux-2-klein-4b.safetensors", M / "ae.safetensors", TEXT_ENCODER,
             R / "eval/s1-distilled-klein/face_score_helpers.py", R / "models/.cache/metrics/lpips"):
    assert file.exists(), file
share = len(swaps) / (len(swaps) + SWAP_REPEATS * len(train))
print(f"{len(train)} real pairs x{SWAP_REPEATS} + {len(swaps)} swaps ({share:.0%} of steps), {STEPS} steps.")
if "--check" in sys.argv:
    sys.exit("Check passed. Nothing cached, trained or rendered. Prompts are in prompts.txt.")


def python(*args):
    if subprocess.run([sys.executable, *map(str, args)], cwd=R, env=ENV, stdin=subprocess.DEVNULL).returncode:
        sys.exit(f"Step failed: {args[:2]}")


def checkpoint(step):
    return LORA / f"{NAME}-step{step:08d}.safetensors"


if checkpoint(STEPS).is_file():
    print("Already trained.")
else:
    assert not list(LORA.glob("*.safetensors")), f"an unfinished run is in {LORA}: move it away first"
    shutil.rmtree(HERE / "cache", ignore_errors=True)
    shared = ["--model_version", "klein-base-4b", "--dataset_config", HERE / "train.toml", "--device", "cuda", "--num_workers", "2"]
    python("-m", "musubi_tuner.flux_2_cache_latents", "--vae", M / "ae.safetensors", "--vae_dtype", "float32", *shared)
    python("-m", "musubi_tuner.flux_2_cache_text_encoder_outputs", "--text_encoder", TEXT_ENCODER, "--batch_size", "1", *shared)
    python("-m", "accelerate.commands.launch", "--num_machines", "1", "--num_processes", "1", "--num_cpu_threads_per_process", "1",
           "--mixed_precision", "bf16", "--dynamo_backend", "no", "-m", "musubi_tuner.flux_2_train_network",
           "--config_file", HERE / "config.toml", "--dit", M / "flux-2-klein-base-4b.safetensors", "--vae", M / "ae.safetensors",
           "--text_encoder", TEXT_ENCODER, "--dataset_config", HERE / "train.toml", "--output_dir", LORA, "--output_name", NAME)

print("Previews: four test pairs at every checkpoint, distilled Klein.", flush=True)
for step in range(EVERY, STEPS + 1, EVERY):
    for c in PREVIEWS:
        render(HERE / "previews" / f"step{step:04d}" / f"{c}.png", [pairs[c]["person"], pairs[c]["garment"]],
               pairs[c]["prompt"], SEED, checkpoint(step))
sheet(HERE / "previews.jpg", [
    [(f"{c} person", pairs[c]["person"])]
    + [(f"step {s}", HERE / "previews" / f"step{s:04d}" / f"{c}.png") for s in range(EVERY, STEPS + 1, EVERY)]
    + [("target", pairs[c]["target"])] for c in PREVIEWS], width=240, height=320)

average = LORA / f"{NAME}-average.safetensors"
if not average.is_file():
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    weights = [load_file(checkpoint(s)) for s in AVERAGED]
    assert weights[0].keys() == weights[1].keys() == weights[2].keys()
    with safe_open(checkpoint(AVERAGED[0]), framework="pt") as f:
        meta = {k: v for k, v in (f.metadata() or {}).items() if not k.startswith("sshs_")}
    meta["ss_averaged_steps"] = ",".join(map(str, AVERAGED))
    save_file({k: __import__("torch").stack([w[k].float() for w in weights]).mean(0).to(v.dtype)
               for k, v in weights[0].items()}, average, metadata=meta)

print("Test: every test pair with two seeds, untrained distilled model and Run 0.", flush=True)
MODELS = {"untrained": None, "run0": average}
for name, adapter in MODELS.items():
    for c in test:
        for k in (0, 1):
            render(HERE / "test" / name / f"{c}-s{k}.png", [pairs[c]["person"], pairs[c]["garment"]], pairs[c]["prompt"],
                   SEED + 100000 * k, adapter)
for k in (0, 1):
    sheet(HERE / f"test-seed{k}.jpg", [[(f"{c} person", pairs[c]["person"]), ("garment", pairs[c]["garment"]),
                                        ("untrained", HERE / "test/untrained" / f"{c}-s{k}.png"),
                                        ("run 0", HERE / "test/run0" / f"{c}-s{k}.png"), ("target", pairs[c]["target"])] for c in test])

print("Scoring on the CPU.", flush=True)
sys.path[:0] = [str(R / "scripts"), str(R / "models/.cache/metrics")]
import lpips
import numpy as np
import torch
from pytorch_fid.inception import InceptionV3
from torchvision.transforms.functional import to_tensor

from evaluate_female_checkpoints import fid, read_rgb, write_rows

torch.set_num_threads(4)
torch.hub.set_dir(str(R / "models/.cache/metrics/weights/hub"))
helpers = {}
text = (R / "eval/s1-distilled-klein/face_score_helpers.py").read_text(encoding="utf-8")
exec(text.split("O=Path")[0], helpers)
exec("def load" + text.split("def load", 1)[1], helpers)
perceptual = lpips.LPIPS(net="alex", verbose=False).eval()
inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval()


def face(path):
    image = helpers["load"](path)
    points = helpers["lm"](image)
    return None if points is None else helpers["emb"](image, points, True)


def sim(a, b):
    return 0.0 if a is None or b is None else float(np.dot(a, b))  # a missing face counts as a failure


with torch.no_grad():
    truth = torch.stack([to_tensor(read_rgb(pairs[c]["target"])) for c in test for _ in (0, 1)])
    features = lambda x: np.concatenate([inception(b)[0].flatten(1).numpy() for b in x.split(2)]).astype(np.float64)
    truth_features = features(truth)
    faces = {c: (face(pairs[c]["person"]), face(pairs[c]["target"])) for c in test}
    rows, per_case = [], []
    for name in MODELS:
        paths = [(c, HERE / "test" / name / f"{c}-s{k}.png") for c in test for k in (0, 1)]
        stack = torch.stack([to_tensor(read_rgb(p)) for _, p in paths])
        distance = [d for a, b in zip(stack.split(2), truth.split(2)) for d in perceptual(a, b, normalize=True).flatten().tolist()]
        current = []
        for (c, path), d in zip(paths, distance):
            output = face(path)
            current.append({"model": name, "case_id": c, "seed_index": path.stem[-1], "lpips_alex": d,
                            "face_vs_input": sim(output, faces[c][0]), "face_vs_target": sim(output, faces[c][1])})
        per_case += current
        people = defaultdict(list)
        for r in current:
            people[pairs[r["case_id"]]["person_id"]].append(r)
        summary = {"model": name, "images": len(current), "fid": fid(truth_features, features(stack))}
        for key in ("lpips_alex", "face_vs_input", "face_vs_target"):
            summary[key] = mean(mean(r[key] for r in group) for group in people.values())  # per person first
        rows.append(summary)
write_rows(HERE / "metrics.csv", rows)
write_rows(HERE / "per-case.csv", per_case)
for summary in rows:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()})
print("Targets, face vs input:", round(mean(sim(a, b) for a, b in faces.values()), 3))
print("done")
