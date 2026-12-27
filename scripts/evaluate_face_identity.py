"""Compare output-to-source ArcFace cosine scores and face detection coverage."""

import argparse
import subprocess
import sys
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch

from evaluate_female_checkpoints import (
    ROOT, TEST_OUTPUT, check_render_protocol, experiment_plan, option, read_generated, read_json,
    read_rgb, write_rows,
)
from face_arcface import alignment_theta, face_embedding, load_arcface
from prepare_face_crops import MODEL_NAME, ensure_yunet, padded_square
from render_female_test import image_path


def detect_face(image, detector):
    rgb = np.asarray(image)
    detector.setInputSize(image.size)
    _, faces = detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return max(faces, key=lambda face: face[-1]) if faces is not None and len(faces) else None


def detect_embedding(image, detector, model):
    strongest = detect_face(image, detector)
    if strongest is None:
        return None
    theta = alignment_theta(strongest[4:14].reshape(5, 2), *image.size)
    pixels = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
    embedding = face_embedding(model, pixels.div_(127.5).sub_(1), theta)
    if not torch.isfinite(embedding).all():
        raise ValueError("ArcFace produced a non-finite face embedding.")
    return embedding


def image_batches(split, plans, output):
    _, preview_cases, _ = plans["arcface"]
    if preview_cases != plans["face-l1"][1]:
        raise ValueError("The two runs use different preview cases, prompts, or seeds.")
    if split == "preview":
        cases = preview_cases
        targets = [read_rgb(Path(case["ground_truth"])) for case in cases]
        base = plans["arcface"][2][0]
        yield cases, "base", 0, read_generated(base.directory, cases, targets)
        for experiment, (_, _, checkpoints) in plans.items():
            for checkpoint in checkpoints[1:]:
                yield cases, experiment, checkpoint.global_step, read_generated(checkpoint.directory, cases, targets)
        return

    render_root = output / "renders"
    protocol = read_json(render_root / "protocol.json")
    cases = protocol["cases"]
    base_root = TEST_OUTPUT / "renders"
    check_render_protocol(base_root / "protocol.json", protocol)
    yield cases, "base", 0, [read_rgb(image_path(base_root, 0, case["case_id"])) for case in cases]
    for experiment, (run, _, checkpoints) in plans.items():
        renders = ROOT / "eval" / run.name / "test-metrics" / "renders"
        check_render_protocol(renders / "protocol.json", protocol)
        for checkpoint in checkpoints[1:]:
            step = checkpoint.global_step
            yield cases, experiment, step, [read_rgb(image_path(renders, step, case["case_id"])) for case in cases]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("preview", "test"), default="preview")
    args = parser.parse_args()
    plans = {}
    for experiment in ("arcface", "face-l1"):
        run, _, cases, checkpoints = experiment_plan(experiment)
        plans[experiment] = run, cases, checkpoints
    arc_run = plans["arcface"][0]
    folder = "checkpoint-metrics" if args.split == "preview" else "test-metrics"
    output = ROOT / "eval" / arc_run.name / folder
    command = read_json(arc_run / "invocation.json")["command_arguments"]
    model = load_arcface(Path(option(command, "--arcface_weights")))
    detector_path = ROOT / "models" / MODEL_NAME
    ensure_yunet(detector_path)
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    detector = cv2.FaceDetectorYN.create(str(detector_path), "", (768, 1024), 0.8, 0.3)

    sources, target_crops, scores, summaries, details = {}, {}, {}, [], []
    for cases, experiment, step, images in image_batches(args.split, plans, output):
        values = {}
        render_face_l1 = []
        output_count, source_count = 0, 0
        for case, image in zip(cases, images, strict=True):
            source_path = case["control_image_path"][0]
            if source_path not in sources:
                sources[source_path] = detect_embedding(read_rgb(Path(source_path)), detector, model)
            source = sources[source_path]
            generated = detect_embedding(image, detector, model)
            source_count += source is not None
            output_count += generated is not None
            cosine = None
            if source is not None and generated is not None:
                cosine = torch.dot(source, generated).clamp(-1, 1).item()
                values[case["case_id"]] = cosine
            details.append({
                "experiment": experiment, "global_step": step, "case_id": case["case_id"],
                "source_detected": int(source is not None), "output_detected": int(generated is not None),
                "source_cosine": cosine,
            })
            if args.split == "test":
                target_path = case["ground_truth"]
                if target_path not in target_crops:
                    target = read_rgb(Path(target_path))
                    face = detect_face(target, detector)
                    if face is None:
                        raise ValueError(f"Missing ground-truth face in {target_path}.")
                    box = padded_square(face, *target.size)
                    target_crops[target_path] = box, np.array(target.crop(box), dtype=np.float32)
                box, pixels = target_crops[target_path]
                prediction = np.array(image.crop(box), dtype=np.float32)
                error = float(np.abs(prediction - pixels).mean() / 127.5)
                render_face_l1.append(error)
                details[-1]["render_face_l1"] = error
        average = mean(values.values()) if values else None
        summaries.append({
            "experiment": experiment, "global_step": step, "n_pairs": len(cases),
            "n_source_detected": source_count, "n_output_detected": output_count,
            "n_scored": len(values), "mean_source_cosine": average,
        })
        if args.split == "test":
            summaries[-1].update(n_render_face_l1=len(render_face_l1), mean_render_face_l1=mean(render_face_l1))
        scores[experiment, step] = values
        print(f"{experiment} step {step}: {average} ({len(values)}/{len(cases)} paired faces)", flush=True)

    paired = []
    for (experiment, step), values in scores.items():
        if experiment != "arcface":
            continue
        for reference, reference_step in (("face-l1", step), ("base", 0)):
            previous = scores[reference, reference_step]
            ids = sorted(values.keys() & previous.keys())
            changes = [values[case] - previous[case] for case in ids]
            paired.append({
                "global_step": step, "reference": reference, "reference_step": reference_step,
                "n_matched_faces": len(ids), "mean_cosine_delta": mean(changes) if changes else None,
                "n_pairs_improved": sum(delta > 0 for delta in changes),
            })
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "identity-metrics.csv", summaries)
    write_rows(output / "per-case-identity.csv", details)
    write_rows(output / "paired-identity.csv", paired)
    if args.split == "test":
        losses = ROOT / "scripts/evaluate_arcface_test_losses.py"
        subprocess.run([sys.executable, "-u", str(losses), "--output-dir", str(output)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
