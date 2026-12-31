"""Score S1: 50-step base/Face-L1 renders against the distilled 4-step renders (old 20 test pairs, CPU)."""
import sys
from pathlib import Path
from statistics import mean

R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "scripts"), str(R / "models/.cache/metrics")]
import cv2
import numpy as np
import torch
import lpips
from PIL import Image
from pytorch_fid.inception import InceptionV3
from torchvision.transforms.functional import to_tensor

from evaluate_female_checkpoints import fid, read_json, read_rgb, write_rows
from evaluate_face_identity import detect_embedding, detect_face
from face_arcface import TEMPLATE, load_arcface
from prepare_face_crops import MODEL_NAME, padded_square
from render_female_test import image_path

OUT = R / "eval/s1-distilled-klein"
STD = R / "eval/tryon-r16-768x1024-female/test-metrics/renders"
L1 = R / "eval/tryon-r16-768x1024-female-face-l1/test-metrics/renders"
helpers = {}
exec((OUT / "face_score_helpers.py").read_text(encoding="utf-8").split("O=Path")[0], helpers)
exec("def lm" + (OUT / "face_score_helpers.py").read_text(encoding="utf-8").split("def lm", 1)[1], helpers)

torch.set_num_threads(4)
torch.hub.set_dir(str(R / "models/.cache/metrics/weights/hub"))
cases = read_json(STD / "protocol.json")["cases"]
ids = [c["case_id"] for c in cases]
net = load_arcface(R / "models/arcface-r50.safetensors")
det = cv2.FaceDetectorYN.create(str(R / "models" / MODEL_NAME), "", (768, 1024), 0.8, 0.3)
perceptual = lpips.LPIPS(net="alex", verbose=False).eval()
inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval()


def inner(image):
    a = np.asarray(image)
    points = helpers["lm"](a)
    return None if points is None else helpers["emb"](a, points, True)


def cos(a, b):
    return None if a is None or b is None else float(np.dot(a, b))


@torch.no_grad()
def features(images):
    return np.concatenate([inception(b)[0].flatten(1).numpy() for b in images.split(2)]).astype(np.float64)


targets = [read_rgb(Path(c["ground_truth"])) for c in cases]
sources = [read_rgb(Path(c["control_image_path"][0])) for c in cases]
truth = torch.stack([to_tensor(i) for i in targets])
truth_features = features(truth)
source_inner = [inner(i) for i in sources]
target_inner = [inner(i) for i in targets]
source_full = [detect_embedding(i, det, net) for i in sources]
boxes = [padded_square(detect_face(t, det), *t.size) for t in targets]

models = {
    "base-50step": [image_path(STD, 0, i) for i in ids],
    "base-distilled": [OUT / "base" / f"{i}.png" for i in ids],
    "facel1-800-50step": [image_path(L1, 800, i) for i in ids],
    "facel1-800-distilled": [OUT / "l1-800" / f"{i}.png" for i in ids],
}
rows, per_case = [], []
with torch.no_grad():
    for name, paths in models.items():
        images = [read_rgb(p) for p in paths]
        stack = torch.stack([to_tensor(i) for i in images])
        distances = [d for a, b in zip(stack.split(2), truth.split(2))
                     for d in perceptual(a, b, normalize=True).flatten().tolist()]
        cur = []
        for k, image in enumerate(images):
            e = inner(image)
            full = detect_embedding(image, det, net)
            l1 = np.abs(np.array(image.crop(boxes[k]), np.float32) - np.array(targets[k].crop(boxes[k]), np.float32)).mean() / 127.5
            cur.append({"model": name, "case_id": ids[k], "lpips_alex": distances[k],
                        "inner_face_vs_input": cos(e, source_inner[k]), "inner_face_vs_target": cos(e, target_inner[k]),
                        "full_face_vs_input": None if full is None or source_full[k] is None
                        else torch.dot(source_full[k], full).clamp(-1, 1).item(),
                        "render_face_l1": float(l1)})
        per_case += cur
        row = {"model": name, "n_pairs": len(ids), "fid": fid(truth_features, features(stack))}
        for key in ("lpips_alex", "inner_face_vs_input", "inner_face_vs_target", "full_face_vs_input", "render_face_l1"):
            values = [c[key] for c in cur if c[key] is not None]
            row[key], row["n_" + key] = mean(values), len(values)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

write_rows(OUT / "metrics.csv", rows)
write_rows(OUT / "per-case.csv", per_case)
print("targets inner face vs input", round(mean(cos(a, b) for a, b in zip(target_inner, source_inner)), 4))

table = {(c["model"], c["case_id"]): c for c in per_case}
rng = np.random.default_rng(42)
for a, b in (("facel1-800-distilled", "facel1-800-50step"), ("facel1-800-distilled", "base-distilled")):
    for key in ("inner_face_vs_input", "inner_face_vs_target", "full_face_vs_input", "lpips_alex"):
        d = np.array([table[a, i][key] - table[b, i][key] for i in ids
                      if table[a, i][key] is not None and table[b, i][key] is not None])
        boot = rng.choice(d, (20000, len(d))).mean(axis=1)
        better = int((d < 0).sum() if key == "lpips_alex" else (d > 0).sum())
        print(f"{a} - {b} {key}: {d.mean():+.4f} [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}] better {better}/{len(d)}")
