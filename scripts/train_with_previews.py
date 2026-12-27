"""Train Klein with fixed test previews next to their ground-truth images."""

import argparse
import csv
import json
import logging
import random
import re
from copy import copy
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from musubi_tuner.flux_2_train_network import Flux2NetworkTrainer, flux2_setup_parser
from musubi_tuner.hv_train_network import clean_memory_on_device, read_config_from_file, setup_parser_common

logger = logging.getLogger(__name__)
PREVIEW_COUNT = 5
PREVIEW_SEED = 42


def write_preview_prompts(index: Path, preview_dir: Path, steps: int) -> Path:
    with index.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < PREVIEW_COUNT:
        raise ValueError(f"Need at least {PREVIEW_COUNT} test pairs in {index}")
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate case IDs in {index}")

    prompts = []
    for row in random.Random(PREVIEW_SEED).sample(rows, PREVIEW_COUNT):
        case_id = row["case_id"]
        if not re.fullmatch(r"\d+-\d+-\d+", case_id):
            raise ValueError(f"Invalid test case ID: {case_id}")
        controls = [row["control_path_0"], row["control_path_1"]]
        ground_truth = row["image_path"]
        for path in [*controls, ground_truth]:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        with Image.open(ground_truth) as target:
            width, height = target.size
        if width % 16 or height % 16:
            raise ValueError(f"Test target dimensions must be divisible by 16: {ground_truth}")
        prompts.append({
            "case_id": case_id,
            "ground_truth": ground_truth,
            "control_image_path": controls,
            "prompt": row["caption"],
            "seed": int(row["seed"]),
            "width": width,
            "height": height,
            "sample_steps": steps,
            "guidance_scale": 4.0,
        })

    preview_dir.mkdir(parents=True, exist_ok=True)
    plan = preview_dir / "test-cases.json"
    with plan.open("x", encoding="utf-8") as handle:
        json.dump(prompts, handle, ensure_ascii=False, indent=2)
    logger.info("Fixed test preview cases: %s", ", ".join(prompt["case_id"] for prompt in prompts))
    return plan


def write_comparison(
    generated: Image.Image, ground_truth: Path, destination: Path, *, generated_label: str = "Generated"
) -> None:
    with Image.open(ground_truth) as target:
        truth = target.convert("RGB")
    if generated.size != truth.size:
        raise ValueError(f"Preview and ground truth differ in size: {generated.size} and {truth.size}")

    width, height = truth.size
    header, gap = 44, 12
    comparison = Image.new("RGB", (2 * width + gap, height + header), "#202124")
    comparison.paste(generated, (0, header))
    comparison.paste(truth, (width + gap, header))
    draw = ImageDraw.Draw(comparison)
    font = ImageFont.load_default(size=22)
    draw.text((12, 10), generated_label, font=font, fill="white")
    draw.text((width + gap + 12, 10), "Ground truth", font=font, fill="white")

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".tmp")
    try:
        comparison.save(partial, format="PNG", compress_level=3)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


class PreviewTrainer(Flux2NetworkTrainer):
    def prepare_sampling(self, args, accelerator, vae_dtype):
        # Prepare preview embeddings before loading the DiT, as in Musubi's native sampling.
        self.preview_parameters, self.preview_vae = super().prepare_sampling(args, accelerator, vae_dtype)
        self.preview_args = copy(args)
        self.preview_args.sample_every_n_steps = args.save_every_n_steps
        return None, None

    def _load_dit_and_swap(self, args, accelerator, dit_weight_dtype):
        # Musubi v0.3.6 loads the base and prepares block swapping here, before attaching LoRA.
        transformer = super()._load_dit_and_swap(args, accelerator, dit_weight_dtype)
        if self.preview_parameters is None:
            return transformer
        preview_args = copy(self.preview_args)
        preview_args.sample_at_first = True
        logger.info("Rendering %d base-model previews before fitting the LoRA", PREVIEW_COUNT)
        with torch.random.fork_rng(devices=[accelerator.device]):
            self.sample_images(
                accelerator, preview_args, None, 0, self.preview_vae,
                transformer, self.preview_parameters, self.dit_dtype,
            )
        return transformer

    def on_post_save(self, args, accelerator, network, transformer, ckpt_name, save_dtype, metadata, force_sync_upload):
        if self.preview_parameters is None:
            return
        checkpoint = re.fullmatch(rf"{re.escape(args.output_name)}-step(\d+)\.safetensors", ckpt_name)
        if checkpoint is None:
            return

        step = int(checkpoint[1])
        model = accelerator.unwrap_model(transformer)
        was_training = model.training
        logger.info("Rendering %d test previews for checkpoint %d", PREVIEW_COUNT, step)
        try:
            with torch.random.fork_rng(devices=[accelerator.device]):
                self.sample_images(
                    accelerator, self.preview_args, None, step, self.preview_vae,
                    transformer, self.preview_parameters, self.dit_dtype,
                )
        except (OSError, RuntimeError, ValueError):
            logger.exception("Test previews incomplete at step %d. The LoRA checkpoint is saved.", step)
            self.preview_vae.to("cpu")
            model.train(was_training)
            model.switch_block_swap_for_training()
            clean_memory_on_device(accelerator.device)

    def save_sample(self, accelerator, args, sample_parameter, sample, save_dir, save_path, steps):
        pixels = sample[0, :, 0].permute(1, 2, 0).float().clamp(0, 1).mul(255).round().byte().cpu().numpy()
        folder = "base" if steps == 0 else f"step{steps:08d}"
        destination = Path(args.output_dir) / "previews" / folder / f'{sample_parameter["case_id"]}.png'
        write_comparison(
            Image.fromarray(pixels), Path(sample_parameter["ground_truth"]), destination,
            generated_label="Base model" if steps == 0 else "Generated",
        )
        logger.info("Test preview: %s", destination)


def add_preview_arguments(parser, *, required: bool = True) -> None:
    parser.add_argument("--preview_index", type=Path, required=required)
    parser.add_argument("--preview_denoise_steps", type=int, default=50)


def configure_previews(args, parser) -> None:
    args.dit_dtype = None
    args.vae_dtype = args.vae_dtype or "float32"
    args.sample_at_first = False
    args.sample_every_n_steps = None
    args.sample_every_n_epochs = None
    args.sample_prompts = None
    if args.preview_index is None:
        return
    if args.preview_denoise_steps < 1 or not args.save_every_n_steps or args.save_every_n_steps < 1:
        parser.error("Previews need positive denoising steps and a step checkpoint interval.")
    preview_dir = Path(args.output_dir) / "previews"
    args.sample_prompts = str(write_preview_prompts(args.preview_index, preview_dir, args.preview_denoise_steps))


def main() -> None:
    parser = flux2_setup_parser(setup_parser_common())
    add_preview_arguments(parser)
    args: argparse.Namespace = read_config_from_file(parser.parse_args(), parser)
    configure_previews(args, parser)
    PreviewTrainer().train(args)


if __name__ == "__main__":
    main()
