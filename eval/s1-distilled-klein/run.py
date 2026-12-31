"""Throwaway test S1: render the old 20 test pairs with distilled Klein 4B (4 steps). Resumable."""
import json, os, subprocess, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory

R = Path("D:/Milad/Training/FLUX2")
OUT = R / "eval/s1-distilled-klein"
BASE = R / "eval/tryon-r16-768x1024-female/test-metrics/renders/protocol.json"
L1 = R / "runs/tryon-r16-768x1024-female-face-l1/tryon-r16-768x1024-female-face-l1-step00000800.safetensors"
cases = json.loads(BASE.read_text(encoding="utf-8"))["cases"]
five = {"045-072-030", "068-048-021", "076-021-050", "082-077-039", "088-081-064"}
jobs = [("l1-800", c, 1.0) for c in cases] + [("base", c, None) for c in cases]
jobs += [(f"l1-800-x{s}", c, s) for s in (0.8, 1.2) for c in cases if c["case_id"] in five]
jobs = jobs[: int(sys.argv[1])] if len(sys.argv) > 1 else jobs
env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_CACHE=str(R / "models/.cache/hub"), HF_HUB_OFFLINE="1")
for i, (tag, c, strength) in enumerate(jobs, 1):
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
               "--control_image_path", *c["control_image_path"], "--prompt", c["prompt"], "--seed", str(c["seed"]), "--save_path", tmp]
        if strength is not None:
            cmd += ["--lora_weight", str(L1), "--lora_multiplier", str(strength)]
        p = subprocess.run(cmd, cwd=R, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        pngs = list(Path(tmp).glob("*.png"))
        if p.returncode or len(pngs) != 1:
            print(p.stdout[-3000:]); sys.exit(f"failed: {tag} {c['case_id']} exit {p.returncode}")
        pngs[0].replace(dst)
    print(f"{i}/{len(jobs)} {tag} {c['case_id']} {time.time()-t:.0f}s", flush=True)
print("done")
