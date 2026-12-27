"""Detect training-target face boxes once on the CPU with OpenCV YuNet."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/{MODEL_NAME}"
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def ensure_yunet(path: Path) -> None:
    if path.is_file():
        payload = path.read_bytes()
    else:
        with urlopen(MODEL_URL, timeout=30) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != MODEL_SHA256:
            raise ValueError("The downloaded YuNet model failed SHA-256 verification.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(payload)
    if hashlib.sha256(payload).hexdigest() != MODEL_SHA256:
        raise ValueError(f"Unexpected YuNet model checksum: {path}")


def padded_square(detection, width: int, height: int) -> list[int]:
    x, y, w, h = detection[:4]
    side = min(math.ceil(1.2 * max(w, h)), width, height)
    left = min(max(round(x + w / 2 - side / 2), 0), width - side)
    top = min(max(round(y + h / 2 - side / 2), 0), height - side)
    return [left, top, left + side, top + side]


def detect_face_crops(manifest: Path, *, include_landmarks: bool = False) -> dict:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines()]
    model_path = ROOT / "models" / MODEL_NAME
    ensure_yunet(model_path)
    cv2.setNumThreads(2)
    detector = cv2.FaceDetectorYN.create(str(model_path), "", (768, 1024), 0.8, 0.3)
    cases = {}
    for row in rows:
        path = (manifest.parent / row["image_path"]).resolve(strict=True)
        case_id = path.stem
        if case_id in cases:
            raise ValueError(f"Duplicate target case ID: {case_id}")
        payload = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read prepared target: {path}")
        height, width = image.shape[:2]
        detector.setInputSize((width, height))
        _, detections = detector.detect(image)
        count = 0 if detections is None else len(detections)
        best = max(detections, key=lambda face: face[-1]) if count else None
        if count != 1:
            print(f"{case_id} has {count} face candidates", flush=True)
        cases[case_id] = {
            "image_path": path.as_posix(),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size": [width, height],
            "box": padded_square(best, width, height) if count else None,
            "confidence": round(float(best[-1]), 4) if count else None,
            "candidates": count,
        }
        if include_landmarks:
            cases[case_id]["landmarks"] = best[4:14].reshape(5, 2).tolist() if count else None

    return {"detector": MODEL_NAME, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-directory", type=Path, default=ROOT / "data/prepared-768x1024-female")
    parser.add_argument("--output", type=Path, help="Defaults to face-crops.json in the prepared directory")
    args = parser.parse_args()
    prepared = args.prepared_directory.resolve()
    output = args.output or prepared / "face-crops.json"
    if output.exists():
        parser.error(f"Choose a fresh output path to preserve the existing crop annotations: {output}")

    records = detect_face_crops(prepared / "train.jsonl")
    cases = records["cases"]
    found = sum(case["box"] is not None for case in cases.values())
    if found == 0:
        raise ValueError(f"YuNet found no faces in {prepared / 'train.jsonl'}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(records, file, indent=2)
        file.write("\n")
    print(f"Saved {found} face crops for {len(cases)} training targets to {output}")


if __name__ == "__main__":
    main()
