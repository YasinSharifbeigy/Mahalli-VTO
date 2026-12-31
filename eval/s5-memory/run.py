"""S5: cache the three datasets, then train 10 steps for each, with and without the decoded face loss."""
import csv, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
from statistics import median

R = Path("D:/Milad/Training/FLUX2")
OUT = R / "eval/s5-memory"
M = R / "models"
env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_CACHE=str(M / ".cache/hub"), HF_HUB_OFFLINE="1")
TE = M / "text_encoder/model-00001-of-00002.safetensors"
DIT = M / "flux-2-klein-base-4b.safetensors"


def run(args, log):
    with log.open("w", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, *map(str, args)], cwd=R, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT).returncode
    return code


def card_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    return int(out.split()[0])


if run([OUT / "prepare.py"], OUT / "prepare.log"):
    sys.exit("prepare failed")
for tag in ("none", "256", "512"):
    data = OUT / f"data-{tag}"
    shared = ["--model_version", "klein-base-4b", "--dataset_config", data / "train.toml", "--device", "cuda", "--num_workers", "2"]
    if run(["-m", "musubi_tuner.flux_2_cache_latents", "--vae", M / "ae.safetensors", "--vae_dtype", "float32", *shared], data / "latents.log"):
        sys.exit(f"latent cache failed: {tag}")
    if tag == "512":
        for f in (OUT / "data-256/cache").glob("*_te.safetensors"):
            shutil.copy2(f, data / "cache" / f.name)
    elif run(["-m", "musubi_tuner.flux_2_cache_text_encoder_outputs", "--text_encoder", TE, "--batch_size", "1", *shared], data / "text.log"):
        sys.exit(f"text cache failed: {tag}")
    print("cached", tag, flush=True)

config = (R / "configs/klein-4b-r16.toml").read_text(encoding="utf-8-sig")
for old, new in (("max_train_steps = 1000", "max_train_steps = 10"), ("lr_warmup_steps = 50", "lr_warmup_steps = 5"),
                 ("save_every_n_steps = 100", "save_every_n_steps = 1000"), ("save_state = true", "save_state = false")):
    assert old in config, old
    config = config.replace(old, new)
(OUT / "config.toml").write_text(config, encoding="utf-8")

results = []
idle = card_used_mib()
for tag in ("none", "256", "512"):
    for weight in (0.0, 0.05):
        name = f"{tag}-{'loss' if weight else 'noloss'}"
        folder = OUT / "runs" / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        data = OUT / f"data-{tag}"
        peak, stop = [0], threading.Event()

        def watch():
            while not stop.wait(2):
                peak[0] = max(peak[0], card_used_mib())

        thread = threading.Thread(target=watch)
        thread.start()
        start = time.time()
        code = run(["-m", "accelerate.commands.launch", "--num_machines", "1", "--num_processes", "1", "--num_cpu_threads_per_process", "1",
                    "--mixed_precision", "bf16", "--dynamo_backend", "no", OUT / "memtrain.py",
                    "--face_crops", data / "face-crops.json", "--face_loss_weight", weight, "--face_max_noise", "1.0",
                    "--config_file", OUT / "config.toml", "--dit", DIT, "--vae", M / "ae.safetensors", "--text_encoder", TE,
                    "--dataset_config", data / "train.toml", "--output_dir", folder, "--output_name", name], folder / "train.log")
        stop.set(); thread.join()
        row = {"run": name, "exit": code, "minutes": round((time.time() - start) / 60, 1), "idle_card_mib": idle, "peak_card_mib": peak[0]}
        if (folder / "memory.csv").exists():
            steps = list(csv.DictReader((folder / "memory.csv").open(encoding="utf-8")))
            row |= {"steps": len(steps), "peak_allocated_gib": max(float(s["allocated_gib"]) for s in steps),
                    "peak_reserved_gib": max(float(s["reserved_gib"]) for s in steps),
                    "median_seconds_per_step": median(float(s["seconds"]) for s in steps[1:] if s["seconds"])}
        results.append(row)
        (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(json.dumps(row), flush=True)
        for f in folder.glob("*.safetensors"):
            f.unlink()
print("done")
