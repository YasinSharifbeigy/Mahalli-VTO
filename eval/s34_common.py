"""Shared helpers for S3 and S4: image preparation, distilled Klein rendering and comparison sheets."""
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageOps

R = Path(__file__).resolve().parents[1]
DATA = Path("D:/Milad/TryOnData/mahalli-v1/fulldata")
M = R / "models"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_CACHE=str(M / ".cache/hub"), HF_HUB_OFFLINE="1")
TEXT_ENCODER = M / "text_encoder/model-00001-of-00002.safetensors"


def find(folder, stem):
    hits = [p for p in folder.glob(stem + ".*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    if len(hits) != 1:
        sys.exit(f"Expected one image named {stem} in {folder}, found {len(hits)}.")
    return hits[0]


def prepare(source, role, out):
    """Same 768x1024 padding as scripts/prepare_data.py."""
    destination = out / "images" / role / f"{source.stem}.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fill = (255, 255, 255) if role.startswith("garment") else (127, 127, 127)
    with Image.open(source) as image:
        oriented = ImageOps.exif_transpose(image).convert("RGBA")
    rgb = Image.new("RGB", oriented.size, fill)
    rgb.paste(oriented, mask=oriented.getchannel("A"))
    ImageOps.pad(rgb, (768, 1024), method=Image.Resampling.LANCZOS, color=fill).save(destination)
    return destination


def render(destination, controls, prompt, seed, adapter=None):
    """One image with distilled Klein (4 steps). Existing images are kept, so a stopped run can be restarted."""
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with TemporaryDirectory(prefix=".r-", dir=destination.parent) as tmp:
        command = [sys.executable, "-m", "musubi_tuner.flux_2_generate_image", "--model_version", "klein-4b",
                   "--dit", M / "flux-2-klein-4b.safetensors", "--vae", M / "ae.safetensors", "--text_encoder", TEXT_ENCODER,
                   "--device", "cuda", "--attn_mode", "sdpa", "--fp8_scaled", "--no_resize_control", "--output_type", "images",
                   "--image_size", "1024", "768", "--infer_steps", "4", "--control_image_path", *controls,
                   "--prompt", prompt, "--seed", seed, "--save_path", tmp]
        if adapter:
            command += ["--lora_weight", adapter, "--lora_multiplier", "1.0"]
        done = subprocess.run([str(c) for c in command], cwd=R, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
        images = list(Path(tmp).glob("*.png"))
        if done.returncode or len(images) != 1:
            print(done.stdout[-3000:])
            sys.exit(f"Render failed for {destination} (exit {done.returncode}).")
        images[0].replace(destination)
    print(f"  {destination.parent.name}/{destination.name}  {time.time() - start:.0f}s", flush=True)


def sheet(path, rows, width=384, height=512):
    """rows: list of lists of (label, image path or None)."""
    canvas = Image.new("RGB", (width * len(rows[0]), (height + 18) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for y, row in enumerate(rows):
        for x, (label, image) in enumerate(row):
            draw.text((x * width + 3, y * (height + 18) + 3), label, fill="red")
            if image:
                with Image.open(image) as opened:
                    canvas.paste(ImageOps.contain(opened.convert("RGB"), (width, height)), (x * width, y * (height + 18) + 18))
    canvas.save(path, quality=90)
    print("Sheet:", path)
