"""Render and cache full-test images using Musubi's single-prompt entry point."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


def image_path(render_root: Path, step: int, case_id: str) -> Path:
    tag = "base" if step == 0 else f"step{step:08d}"
    return render_root / tag / f"{case_id}.png"


def check_image(path: Path, case: dict) -> None:
    with Image.open(path) as image:
        if image.size != (case["width"], case["height"]):
            raise ValueError(f"{path} has size {image.size}. Expected {(case['width'], case['height'])}.")
        image.verify()


def inference_protocol(
    cases: list[dict],
    dit: Path, vae: Path, text_encoder: Path, blocks_to_swap: int,
) -> dict:
    input_checksums = {}
    for path in sorted({path for case in cases for path in (case["ground_truth"], *case["control_image_path"])}):
        with Path(path).open("rb") as file:
            input_checksums[path] = hashlib.file_digest(file, "sha256").hexdigest()
    return {
        "cases": cases,
        "input_sha256": input_checksums,
        "base_weights": [
            {"path": str(path), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in (dit, vae, text_encoder)
        ],
        "model_version": "klein-base-4b",
        "attention": "sdpa",
        "scaled_fp8": True,
        "blocks_to_swap": blocks_to_swap,
        "lora_multiplier": 1.0,
    }


def render_test(root: Path, render_root: Path, protocol: dict, models: dict[int, Path | None]) -> None:
    cases = protocol["cases"]
    dit, vae, text_encoder = (Path(weight["path"]) for weight in protocol["base_weights"])
    model_paths = [dit, vae, text_encoder, *(path for path in models.values() if path is not None)]
    for path in model_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    render_root.mkdir(parents=True, exist_ok=True)
    protocol_path = render_root / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"Inference settings differ from {protocol_path}. Choose a fresh --output-dir for the new settings.")
    else:
        with protocol_path.open("x", encoding="utf-8") as file:
            json.dump(protocol, file, indent=2, ensure_ascii=False)
            file.write("\n")

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    hub = root / "models/.cache/hub"
    if (hub / "models--Qwen--Qwen3-4B/refs/main").is_file():
        env.update(HF_HUB_CACHE=str(hub), HF_HUB_OFFLINE="1")
    command = [
        sys.executable, "-m", "musubi_tuner.flux_2_generate_image",
        "--model_version", "klein-base-4b", "--dit", str(dit), "--vae", str(vae),
        "--text_encoder", str(text_encoder), "--device", "cuda", "--attn_mode", "sdpa",
        "--fp8_scaled", "--blocks_to_swap", str(protocol["blocks_to_swap"]), "--no_resize_control",
        "--output_type", "images",
    ]

    for step, adapter in models.items():
        model_dir = image_path(render_root, step, cases[0]["case_id"]).parent
        model_dir.mkdir(exist_ok=True)
        if adapter is not None:
            stat = adapter.stat()
            source = {"adapter": str(adapter), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            source_path = model_dir / "checkpoint.json"
            if source_path.exists():
                if json.loads(source_path.read_text(encoding="utf-8")) != source:
                    raise ValueError(f"Checkpoint changed for {model_dir}. Choose a fresh --output-dir.")
            else:
                with source_path.open("x", encoding="utf-8") as file:
                    json.dump(source, file, indent=2)
        for case in cases:
            destination = image_path(render_root, step, case["case_id"])
            if destination.exists():
                check_image(destination, case)
                continue
            print(f"Rendering {model_dir.name}/{case['case_id']}", flush=True)
            with TemporaryDirectory(prefix=f".{case['case_id']}-", dir=model_dir) as temporary:
                staging = Path(temporary).resolve()
                if staging.parent != model_dir.resolve():
                    raise ValueError(f"Unexpected render directory: {staging}")
                args = command + [
                    "--image_size", str(case["height"]), str(case["width"]),
                    "--infer_steps", str(case["sample_steps"]), "--guidance_scale", str(case["guidance_scale"]),
                    "--control_image_path", *case["control_image_path"], "--prompt", case["prompt"],
                    "--seed", str(case["seed"]), "--save_path", str(staging),
                ]
                if adapter is not None:
                    args += ["--lora_weight", str(adapter), "--lora_multiplier", "1.0"]
                subprocess.run(args, cwd=root, env=env, check=True)
                outputs = list(staging.glob("*.png"))
                if len(outputs) != 1:
                    raise ValueError(f"Expected one generated PNG for {destination}.")
                check_image(outputs[0], case)
                outputs[0].replace(destination)
