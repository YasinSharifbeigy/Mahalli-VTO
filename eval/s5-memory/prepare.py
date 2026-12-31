"""S5: build three 10-case datasets from the old female train split: no close-up, 256 and 512 close-up."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

R = Path("D:/Milad/Training/FLUX2")
SRC = R / "data/prepared-768x1024-female"
OUT = R / "eval/s5-memory"
rows = [json.loads(l) for l in (SRC / "train.jsonl").read_text(encoding="utf-8-sig").splitlines()][::7][:10]
crops = json.loads((SRC / "face-crops.json").read_text(encoding="utf-8-sig"))
det = cv2.FaceDetectorYN.create(str(R / "models/face_detection_yunet_2023mar.onnx"), "", (768, 1024), 0.7, 0.3)


def closeup(path, size):
    image = Image.open(path).convert("RGB")
    det.setInputSize(image.size)
    _, faces = det.detect(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    x, y, w, h = max(faces, key=lambda f: f[-1])[:4]
    half = max(w, h)
    cx, cy = x + w / 2, y + h / 2
    return image.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half))).resize((size, size), Image.Resampling.LANCZOS)


for tag in ("none", "256", "512"):
    folder = OUT / f"data-{tag}"
    (folder / "closeup").mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        row = dict(row)
        if tag != "none":
            path = folder / "closeup" / Path(row["control_path_0"]).name
            closeup(row["control_path_0"], int(tag)).save(path)
            row["control_path_2"] = path.as_posix()
            row["caption"] += " Image 3 is a close-up of her face."
        lines.append(json.dumps(row))
    (folder / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ids = [Path(r["image_path"]).stem for r in rows]
    (folder / "face-crops.json").write_text(json.dumps(dict(crops, cases={i: crops["cases"][i] for i in ids})), encoding="utf-8")
    toml = (SRC / "train.toml").read_text(encoding="utf-8-sig")
    base = SRC.as_posix()
    toml = toml.replace(f"{base}/train.jsonl", f"{folder.as_posix()}/train.jsonl").replace(f"{base}/cache/train", f"{folder.as_posix()}/cache")
    assert toml.count(folder.as_posix()) == 2, toml
    (folder / "train.toml").write_text(toml, encoding="utf-8")
    print(tag, len(rows), "cases")
