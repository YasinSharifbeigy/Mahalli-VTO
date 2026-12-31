"""S4 check: render the four overfit pairs with the same adapter on the BASE model (50 steps, CFG 4.0).

Run from D:\\Milad\\Training\\FLUX2:  .\\.venv\\Scripts\\python.exe eval\\s4-overfit\\render_base.py
Add --check to validate the inputs without using the GPU. About 25 minutes.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from s34_common import ENV, M, R, TEXT_ENCODER, sheet

ADAPTER = HERE / "run/s4-overfit.safetensors"
DIT = M / "flux-2-klein-base-4b.safetensors"
rows = [json.loads(line) for line in (HERE / "train.jsonl").read_text(encoding="utf-8").splitlines()]
for path in [ADAPTER, DIT, *(Path(r[k]) for r in rows for k in ("image_path", "control_path_0", "control_path_1"))]:
    assert path.is_file(), path
if "--check" in sys.argv:
    sys.exit("Check passed. Nothing rendered.")

out = HERE / "renders-base"
out.mkdir(exist_ok=True)
for number, row in enumerate(rows, 1):
    destination = out / Path(row["image_path"]).name
    if destination.exists():
        continue
    start = time.time()
    with TemporaryDirectory(prefix=".r-", dir=out) as tmp:
        command = [sys.executable, "-m", "musubi_tuner.flux_2_generate_image", "--model_version", "klein-base-4b",
                   "--dit", DIT, "--vae", M / "ae.safetensors", "--text_encoder", TEXT_ENCODER, "--device", "cuda",
                   "--attn_mode", "sdpa", "--fp8_scaled", "--no_resize_control", "--output_type", "images",
                   "--image_size", "1024", "768", "--infer_steps", "50", "--guidance_scale", "4.0",
                   "--control_image_path", row["control_path_0"], row["control_path_1"], "--prompt", row["caption"],
                   "--seed", "42", "--save_path", tmp, "--lora_weight", ADAPTER, "--lora_multiplier", "1.0"]
        print(f"{number}/{len(rows)} {destination.name}", flush=True)
        if subprocess.run([str(c) for c in command], cwd=R, env=ENV, stdin=subprocess.DEVNULL).returncode:
            sys.exit(f"Render failed for {destination.name}")
        images = list(Path(tmp).glob("*.png"))
        assert len(images) == 1, images
        images[0].replace(destination)
    print(f"  done in {time.time() - start:.0f}s", flush=True)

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


lines = [f"{'case':<14}{'model':<11}{'vs input':>9}{'vs target':>10}{'target vs input':>17}  face"]
passed = {"distilled": 0, "base": 0}
for row in rows:
    case = Path(row["image_path"]).stem
    source, target = face(row["control_path_0"]), face(row["image_path"])
    for model, folder in (("distilled", "renders"), ("base", "renders-base")):
        output = face(HERE / folder / f"{case}.png")
        a, b, c = sim(source, output), sim(target, output), sim(source, target)
        ok = a >= c - 0.03
        passed[model] += ok
        lines.append(f"{case:<14}{model:<11}{a:9.3f}{b:10.3f}{c:17.3f}  {'PASS' if ok else 'FAIL'}")
lines.append(f"Faces passed: distilled {passed['distilled']} of {len(rows)}, base {passed['base']} of {len(rows)}.")
(HERE / "result-base.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
sheet(HERE / "s4-base-comparison.jpg", [[
    (f"{Path(r['image_path']).stem} person", r["control_path_0"]), ("distilled, 4 steps", HERE / "renders" / Path(r["image_path"]).name),
    ("base, 50 steps", out / Path(r["image_path"]).name), ("target", r["image_path"])] for r in rows])
print("done")
