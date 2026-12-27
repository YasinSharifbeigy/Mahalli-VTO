"""Recompute the Face L1 training objective on fixed examples across saved checkpoints."""

import argparse
import random
import tomllib
from statistics import mean
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from musubi_tuner.networks.lora_flux_2 import create_arch_network_from_weights

from evaluate_female_checkpoints import EXPERIMENTS, ROOT, build_plan, read_json, write_rows
from train_face_l1 import FaceL1Trainer, face_l1_parser

SEED = 42
NOISE_FRACTIONS = (0.20, 0.30, 0.40, 0.50) * 2


def load_probes(trainer, args):
    group, _, _ = trainer._build_dataset(args)
    manager = group.datasets[0].batch_manager
    by_person = {}
    for index, (bucket, item) in enumerate(manager.bucket_batch_indices):
        case_id = manager.buckets[bucket][item].item_key
        if trainer.face_targets[case_id] is not None:
            person_id = case_id.split("-")[1]
            by_person.setdefault(person_id, []).append((case_id, index))

    rng = random.Random(SEED)
    selected_people = rng.sample(sorted(by_person), len(NOISE_FRACTIONS))
    for person_id, fraction in zip(selected_people, NOISE_FRACTIONS, strict=True):
        case_id, index = rng.choice(sorted(by_person[person_id]))
        batch = manager[index]
        latents = batch["latents"]
        seed = rng.randrange(2**32)
        noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(seed), dtype=latents.dtype)
        yield {
            "case_id": case_id, "noise_seed": seed, "noise_fraction": fraction,
            "batch": batch, "noise": noise,
        }


def load_probe_args(run):
    command = read_json(run / "invocation.json")["command_arguments"]
    config = tomllib.loads((run / "train-config.toml").read_text(encoding="utf-8-sig"))
    args = face_l1_parser().parse_args(
        command[command.index("--preview_index"):], namespace=argparse.Namespace(**config),
    )
    args.gradient_checkpointing = False
    return args


def load_probe_models(trainer, args, adapter):
    accelerator = SimpleNamespace(device=torch.device("cuda"))
    transformer = trainer.load_transformer(
        accelerator, args, args.dit, "torch", args.split_attn, accelerator.device, None,
    ).eval().requires_grad_(False)
    lora = create_arch_network_from_weights(1.0, load_file(adapter), unet=transformer)
    lora.apply_to(None, transformer, apply_text_encoder=False)
    lora.to(accelerator.device).eval().requires_grad_(False)
    return accelerator, transformer, lora


def measure_probe(trainer, args, accelerator, transformer, batch, noise, fraction, step):
    latents = batch["latents"]
    noisy = ((1 - fraction) * latents + fraction * noise).to(accelerator.device)
    timesteps = torch.tensor([1000 * fraction + 1], device=accelerator.device, dtype=torch.float32)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        prediction = trainer.call_dit(
            args, accelerator, transformer, latents, batch, noise.to(accelerator.device),
            noisy, timesteps, torch.float32,
        )
    total, metrics = trainer.compute_loss(
        args, prediction, timesteps, None, torch.bfloat16, torch.float32, step,
    )
    face_l1 = metrics["loss/face_l1"]
    scores = {
        "face_l1": face_l1, "weighted_face_l1": args.face_loss_weight * face_l1,
        "flow_mse": metrics["loss/face_flow"], "total_loss": total.item(),
    }
    if "loss/arcface" in metrics:
        scores["arcface_loss"] = metrics["loss/arcface"]
    return scores


@torch.no_grad()
def main():
    first, resumed = (ROOT / "runs" / name for name in EXPERIMENTS["face-l1"])
    _, checkpoints = build_plan(first, resumed)
    args = load_probe_args(first)
    trainer = FaceL1Trainer()
    trainer.handle_model_specific_args(args)
    probes = list(load_probes(trainer, args))
    if max(NOISE_FRACTIONS) > args.face_max_noise:
        raise ValueError("A probe falls outside the training run's Face L1 noise range.")

    accelerator, transformer, lora = load_probe_models(trainer, args, checkpoints[1].adapter)

    summaries, cases = [], []
    for checkpoint in checkpoints:
        if checkpoint.adapter is not None:
            lora.load_state_dict(load_file(checkpoint.adapter))
        lora.set_enabled(checkpoint.adapter is not None)
        rows = []
        key = {"global_step": checkpoint.global_step, "run": checkpoint.run, "local_step": checkpoint.local_step}
        for probe in probes:
            batch, fraction, noise = probe["batch"], probe["noise_fraction"], probe["noise"]
            metrics = measure_probe(trainer, args, accelerator, transformer, batch, noise, fraction, checkpoint.global_step)
            rows.append(key | {
                "case_id": probe["case_id"], "noise_seed": probe["noise_seed"], "noise_fraction": fraction,
            } | metrics)
        cases.extend(rows)
        summary = key | {"n_probes": len(rows)} | {
            f"mean_{field}": mean(row[field] for row in rows)
            for field in ("face_l1", "weighted_face_l1", "flow_mse", "total_loss")
        }
        summaries.append(summary)
        print(f"Step {checkpoint.global_step:>4}  face L1 {summary['mean_face_l1']:.6f}  "
              f"flow MSE {summary['mean_flow_mse']:.6f}  total {summary['mean_total_loss']:.6f}", flush=True)

    output = ROOT / "eval" / first.name / "loss-probe"
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "metrics.csv", summaries)
    write_rows(output / "per-probe.csv", cases)
    print(f"Saved fixed-probe loss scores to {output}", flush=True)


if __name__ == "__main__":
    main()
