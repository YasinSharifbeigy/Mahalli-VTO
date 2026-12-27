"""Cache target-only ArcFace embeddings and five-landmark alignments for training."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from face_arcface import ALIGNMENT, alignment_theta, face_embedding, file_sha256, load_arcface
from prepare_face_crops import ROOT, detect_face_crops


@torch.no_grad()
def cache_arcface_targets(manifest, face_crops, weights, output):
    original = json.loads(face_crops.read_text(encoding="utf-8-sig"))["cases"]
    detected = detect_face_crops(manifest, include_landmarks=True)["cases"]
    if original.keys() != detected.keys():
        raise ValueError(f"The face-crop file must describe {manifest}.")

    torch.set_num_threads(4)
    model = load_arcface(weights)
    tensors = {}
    for case_id, record in detected.items():
        crop = original[case_id]
        path = Path(record["image_path"])
        if Path(crop["image_path"]).resolve() != path or crop["sha256"] != record["sha256"]:
            raise ValueError(f"{case_id}: prepared image changed. Rebuild the face-crop file.")
        if crop["box"] is None or record["landmarks"] is None:
            print(f"{case_id}: skipped ArcFace because the target face is missing.", flush=True)
            continue
        theta = alignment_theta(record["landmarks"], *record["size"])
        with Image.open(path) as image:
            rgb = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32))
        rgb = rgb.permute(2, 0, 1).unsqueeze(0).div_(127.5).sub_(1)
        embedding = face_embedding(model, rgb, theta)
        if not torch.isfinite(embedding).all() or abs(embedding.norm().item() - 1) > 1e-4:
            raise ValueError(f"{case_id}: invalid target embedding.")
        tensors[f"{case_id}.theta"] = theta.contiguous()
        tensors[f"{case_id}.embedding"] = embedding.contiguous()
    if not tensors:
        raise ValueError(f"{manifest} has no usable ArcFace targets.")

    metadata = {
        "alignment": ALIGNMENT,
        "weights_sha256": file_sha256(weights),
        "face_crops_sha256": file_sha256(face_crops),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".arcface-", dir=output.parent) as temp:
        staging = Path(temp) / output.name
        save_file(tensors, staging, metadata=metadata)
        staging.rename(output)
    print(f"Cached {len(tensors) // 2}/{len(original)} target embeddings in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-directory", type=Path, default=ROOT / "data/prepared-768x1024-female")
    parser.add_argument("--weights", type=Path, default=ROOT / "models/arcface-r50.safetensors")
    parser.add_argument("--face-crops", type=Path, help="Defaults to face-crops.json in the prepared directory.")
    parser.add_argument("--output", type=Path, help="Defaults to arcface-targets.safetensors in the prepared directory.")
    args = parser.parse_args()
    prepared = args.prepared_directory.resolve()
    face_crops = args.face_crops or prepared / "face-crops.json"
    output = args.output or prepared / "arcface-targets.safetensors"
    if output.exists():
        parser.error(f"Choose a fresh ArcFace cache output: {output}")
    cache_arcface_targets(prepared / "train.jsonl", face_crops, args.weights, output)


if __name__ == "__main__":
    main()
