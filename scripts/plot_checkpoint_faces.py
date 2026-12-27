"""Make matching face or full-body grids on the 20-pair female comparison split."""

import argparse
import csv
import os
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from filelock import FileLock
from PIL import Image, ImageDraw, ImageFont

from evaluate_female_checkpoints import (
    ARCFACE_RUN, ROOT, TEST_OUTPUT, check_render_protocol, check_shared_base,
    experiment_plan, option, read_json, training_stage,
)
from prepare_face_crops import MODEL_NAME, ensure_yunet, padded_square
from render_female_test import image_path, inference_protocol, render_test

HISTORICAL = {"initial": "tryon-r16-768x1024", "prompts3": "tryon-r16-768x1024-prompts3"}
LABELS = {
    "initial": "Initial LoRA",
    "prompts3": "Prompts3 LoRA",
    "female": "Female-only LoRA",
    "face-l1": "Female-only LoRA with face L1",
    "arcface": "Female-only LoRA with face L1 and ArcFace",
}
BASE_ROOT = TEST_OUTPUT / "renders"
REFERENCE_PROTOCOL = ROOT / "eval" / ARCFACE_RUN.name / "test-metrics/renders/protocol.json"
TILE_SIZE = 180


def load_run(experiment):
    if experiment in HISTORICAL:
        run = ROOT / "runs" / HISTORICAL[experiment]
        invocation = read_json(run / "invocation.json")
        checkpoints = training_stage(run, invocation["command_arguments"], 0)
    else:
        run, _, _, checkpoints = experiment_plan(experiment)
        checkpoints = checkpoints[1:]
        invocation = read_json(run / "invocation.json")
    return run, invocation, {item.global_step: item.adapter for item in checkpoints}


def face_box(image, detector):
    detector.setInputSize(image.size)
    _, faces = detector.detect(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    if faces is None or not len(faces):
        return None
    return padded_square(max(faces, key=lambda face: face[-1]), *image.size)


def read_image(path, case):
    with Image.open(path) as source:
        result = source.convert("RGB")
    if result.size != (case["width"], case["height"]):
        raise ValueError(f"Unexpected image size in {path}: {result.size}")
    return result


def paste_face(sheet, image, box, position, missing=False):
    face = image.crop(box).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS)
    sheet.paste(face, position)
    if missing:
        x, y = position
        ImageDraw.Draw(sheet).rectangle((x, y, x + TILE_SIZE - 1, y + TILE_SIZE - 1), outline="#aa500e", width=4)


def figure(output, label, cases, steps, overlap, view):
    full_body = view == "full-body"
    if full_body:
        tile_width, tile_height = 240, 320
        references = ["Input person", "Garment", "Ground truth"]
        title_text, generated = "Full-body comparison across checkpoints", "Generated try-on images by training step"
    else:
        tile_width = tile_height = TILE_SIZE
        references = ["Input person", "Ground truth"]
        title_text, generated = "Face comparison across checkpoints", "Generated faces by training step"
        model_path = ROOT / "models" / MODEL_NAME
        ensure_yunet(model_path)
        cv2.setNumThreads(2)
        detector = cv2.FaceDetectorYN.create(str(model_path), "", (768, 1024), 0.8, 0.3)

    fonts = Path(os.environ["WINDIR"]) / "Fonts"
    title = ImageFont.truetype(str(fonts / "segoeuib.ttf"), 42)
    body = ImageFont.truetype(str(fonts / "segoeui.ttf"), 23)
    header = ImageFont.truetype(str(fonts / "segoeuib.ttf"), 22)
    small = ImageFont.truetype(str(fonts / "segoeuib.ttf"), 20)
    case_font = ImageFont.truetype(str(fonts / "consola.ttf"), 20)

    margin, gap = 32, 10
    first = margin + 162
    stride = tile_width + gap
    base = first + len(references) * stride + 18
    tuned = base + stride + 18
    reference_columns = [first + i * stride for i in range(len(references))]
    columns = [*reference_columns, base, *[tuned + i * stride for i in range(len(steps))]]
    width = columns[-1] + tile_width + margin
    top, row_height = 191, tile_height + 12
    bottom = top + len(cases) * row_height
    sheet = Image.new("RGB", (width, bottom + margin + 32), "#ffffff")
    draw = ImageDraw.Draw(sheet)
    ink, muted, accent, rule = "#14243b", "#40536a", "#006765", "#c4d2de"

    subtitle = f"{label}  |  {len(cases)} test pairs"
    if overlap:
        subtitle += f"  |  {overlap} pairs also in this run's training set"
    draw.text((margin, 22), title_text, font=title, fill=ink)
    draw.text((margin, 82), subtitle, font=body, fill=muted)
    draw.text((first, 129), "References", font=small, fill=muted)
    draw.text((base, 129), generated, font=small, fill=accent)
    draw.line((first, 155, reference_columns[-1] + tile_width, 155), fill=rule, width=2)
    draw.line((base, 155, columns[-1] + tile_width, 155), fill="#7eb4b1", width=2)
    draw.text((margin, 173), "Test case", font=header, fill=ink, anchor="lm")
    labels = [*references, "Base", *[f"{step:,}" for step in steps]]
    for left, text in zip(columns, labels, strict=True):
        draw.text((left + tile_width // 2, 173), text, font=header, fill=ink, anchor="mm")

    rendered = output / "renders"
    missing_faces = 0
    for row, case in enumerate(cases):
        case_id = case["case_id"]
        y = top + row * row_height
        if row % 2 == 0:
            draw.rectangle((margin - 8, y, width - margin + 7, y + row_height - 1), fill="#f1f5f9")
        draw.text((margin, y + row_height // 2), case_id, font=case_font, fill=muted, anchor="lm")

        target_path = Path(case["ground_truth"])
        target = read_image(target_path, case)
        if not full_body:
            target_box = face_box(target, detector)
            if target_box is None:
                raise ValueError(f"No face detected in the test reference for {case_id}.")
        controls = [Path(path) for path in case["control_image_path"]]
        paths = [*(controls if full_body else controls[:1]), target_path, image_path(BASE_ROOT, 0, case_id)]
        paths.extend(image_path(rendered, step, case_id) for step in steps)
        for left, path in zip(columns, paths, strict=True):
            position = (left, y + 6)
            image = target if path == target_path else read_image(path, case)
            if full_body:
                sheet.paste(image.resize((tile_width, tile_height), Image.Resampling.LANCZOS), position)
                continue
            box = target_box if path == target_path else face_box(image, detector)
            paste_face(sheet, image, box or target_box, position, missing=box is None)
            missing_faces += box is None

    for separator in (base - 14, tuned - 14):
        draw.line((separator, top, separator, bottom - 1), fill=rule, width=2)
    if missing_faces:
        draw.text((margin, bottom + 12), "Orange border marks a missed face detection. The crop uses the ground-truth face box.",
                  font=body, fill=muted)
    path = output / f"checkpoint-{view}-grid.png"
    with TemporaryDirectory(prefix=".grid-", dir=output) as directory:
        temporary = Path(directory) / path.name
        sheet.save(temporary, dpi=(200, 200))
        with Image.open(temporary) as image:
            image.verify()
        temporary.replace(path)
    info = f"{len(cases)} rows × {len(columns)} panels"
    if not full_body:
        info += f"  |  {missing_faces} missed detections"
    print(f"Wrote {path}  |  {info}", flush=True)


def run_experiment(experiment, protocol, args):
    run, invocation, adapters = load_run(experiment)
    cases = protocol["cases"]
    output = ROOT / "eval" / run.name / "test-metrics"
    render_root = output / "renders"
    saved_protocol = render_root / "protocol.json"
    if saved_protocol.exists():
        check_render_protocol(saved_protocol, protocol)
    expected = [image_path(render_root, step, case["case_id"]) for step in adapters for case in cases]
    missing = [path for path in expected if not path.is_file()]
    with (Path(invocation["prepared_directory"]) / "train-index.csv").open(encoding="utf-8-sig", newline="") as file:
        trained_pairs = {row["case_id"] for row in csv.DictReader(file)}
    overlap = len(trained_pairs & {case["case_id"] for case in cases})
    print(f"{experiment}: {len(cases)} cases, {len(adapters)} checkpoints, {len(missing)} renders pending, "
          f"{overlap} exact training pairs in the comparison split", flush=True)
    if args.check_only:
        return
    if missing and args.wait_for_renders:
        print(f"Waiting for the separate render job to finish {experiment}.", flush=True)
        while missing:
            time.sleep(60)
            missing = [path for path in missing if not path.is_file()]
        check_render_protocol(saved_protocol, protocol)
    if missing and not args.render_missing:
        raise FileNotFoundError(f"{experiment} is missing {len(missing)} renders. Use --render-missing to generate them.")
    if missing:
        command = invocation["command_arguments"]
        weights = [Path(option(command, flag)) for flag in ("--dit", "--vae", "--text_encoder")]
        active_protocol = inference_protocol(cases, *weights, protocol["blocks_to_swap"])
        check_render_protocol(REFERENCE_PROTOCOL, active_protocol)
        if saved_protocol.exists():
            active_protocol = read_json(saved_protocol)
        render_test(ROOT, render_root, active_protocol, adapters)
    figure(output, LABELS[experiment], cases, sorted(adapters), overlap, args.view)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", choices=LABELS, default=["female", "face-l1"])
    parser.add_argument("--view", choices=("face", "full-body"), default="face")
    render_mode = parser.add_mutually_exclusive_group()
    render_mode.add_argument("--render-missing", action="store_true", help="Render missing cases with the shared test settings.")
    render_mode.add_argument("--wait-for-renders", action="store_true", help="Wait for another job to save missing renders.")
    parser.add_argument("--check-only", action="store_true", help="Check the split, adapters, and render coverage.")
    args = parser.parse_args()
    protocol = read_json(REFERENCE_PROTOCOL)
    check_shared_base(BASE_ROOT, protocol)
    lock = FileLock(ROOT / "eval/.checkpoint-face-grids.lock", timeout=0) if args.render_missing else nullcontext()
    with lock:
        for name in dict.fromkeys(args.experiments):
            run_experiment(name, protocol, args)


if __name__ == "__main__":
    main()
