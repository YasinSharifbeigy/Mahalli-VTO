"""S2: render the old 20 test pairs on distilled Klein with the 900, 1000 and averaged adapters. Resumable."""
import json, os, subprocess, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory

R = Path("D:/Milad/Training/FLUX2")
OUT = R / "eval/s2-averaging"
RUN = R / "runs/tryon-r16-768x1024-female-face-l1-to1000"
ADAPTERS = {"avg": OUT / "l1-avg-800-900-1000.safetensors",
            "l1-900": RUN / "tryon-r16-768x1024-female-face-l1-to1000-step00000100.safetensors",
            "l1-1000": RUN / "tryon-r16-768x1024-female-face-l1-to1000-step00000200.safetensors"}
cases = json.loads((R / "eval/tryon-r16-768x1024-female/test-metrics/renders/protocol.json").read_text(encoding="utf-8"))["cases"]
jobs = [(tag, c) for tag in ADAPTERS for c in cases]
env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_CACHE=str(R / "models/.cache/hub"), HF_HUB_OFFLINE="1")
for i, (tag, c) in enumerate(jobs, 1):
    dst = OUT / tag / f"{c['case_id']}.png"
    if dst.exists():
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with TemporaryDirectory(prefix=".r-", dir=dst.parent) as tmp:
        cmd = [sys.executable, "-m", "musubi_tuner.flux_2_generate_image", "--model_version", "klein-4b",
               "--dit", str(R / "models/flux-2-klein-4b.safetensors"), "--vae", str(R / "models/ae.safetensors"),
               "--text_encoder", str(R / "models/text_encoder/model-00001-of-00002.safetensors"),
               "--device", "cuda", "--attn_mode", "sdpa", "--fp8_scaled", "--no_resize_control", "--output_type", "images",
               "--image_size", str(c["height"]), str(c["width"]), "--infer_steps", "4",
               "--control_image_path", *c["control_image_path"], "--prompt", c["prompt"], "--seed", str(c["seed"]), "--save_path", tmp,
               "--lora_weight", str(ADAPTERS[tag]), "--lora_multiplier", "1.0"]
        p = subprocess.run(cmd, cwd=R, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        pngs = list(Path(tmp).glob("*.png"))
        if p.returncode or len(pngs) != 1:
            print(p.stdout[-3000:]); sys.exit(f"failed: {tag} {c['case_id']} exit {p.returncode}")
        pngs[0].replace(dst)
    print(f"{i}/{len(jobs)} {tag} {c['case_id']} {time.time()-t:.0f}s", flush=True)
print("done")
