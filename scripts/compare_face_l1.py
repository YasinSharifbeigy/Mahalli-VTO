"""Compare the training-style face-crop loss on matched training and test cases."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from copy import copy
from pathlib import Path
from statistics import mean

import numpy as np
import toml
import torch
from filelock import FileLock
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file

from evaluate_female_checkpoints import EXPERIMENTS, ROOT, build_plan, option, read_json, training_stage, write_rows
from face_arcface import file_sha256
from measure_face_l1_checkpoints import load_probe_args, load_probe_models, measure_probe
from prepare_arcface_targets import cache_arcface_targets
from prepare_face_crops import MODEL_SHA256, detect_face_crops
from train_face_l1 import FaceL1Trainer

PREPARED = ROOT / "data/prepared-768x1024-female"
OUTPUT = ROOT / "eval/face-l1-comparison"
HISTORICAL = {"initial": "tryon-r16-768x1024", "prompts3": "tryon-r16-768x1024-prompts3"}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_stamp(path: Path) -> dict:
    path = path.resolve(strict=True)
    stat = path.stat()
    return {"path": path.as_posix(), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def plan_experiments(names, steps, face_runs, face_plan):
    models = [("base", face_plan[0])]
    training = []
    reference = read_json(face_runs[0] / "invocation.json")["command_arguments"]
    for name in names:
        if name in HISTORICAL:
            runs = [ROOT / "runs" / HISTORICAL[name]]
            first = read_json(runs[0] / "invocation.json")
            checkpoints = training_stage(runs[0], first["command_arguments"], 0)
        else:
            runs = [ROOT / "runs" / run for run in EXPERIMENTS[name]]
            checkpoints = face_plan[1:] if name == "face-l1" else build_plan(*runs)[1][1:]

        for run in runs:
            invocation = read_json(run / "invocation.json")
            for flag in ("--dit", "--vae", "--text_encoder"):
                if Path(option(invocation["command_arguments"], flag)).resolve() != Path(option(reference, flag)).resolve():
                    raise ValueError(f"{run.name} uses different {flag} weights.")
        training.append(read_rows(Path(invocation["prepared_directory"]) / "train-index.csv"))
        available = {item.global_step: item for item in checkpoints}
        for step in steps:
            if step not in available:
                raise ValueError(f"{name} has no checkpoint at cumulative step {step}.")
            models.append((name, available[step]))
    return models, training


def matched_cases(split, training, limit):
    candidates = read_rows(PREPARED / f"{split}-index.csv")
    if split == "train":
        common = set.intersection(*({row["case_id"] for row in rows} for rows in training))
        cases = [row for row in candidates if row["case_id"] in common]
    else:
        seen_people = {row["identity_id"] for rows in training for row in rows}
        seen_garments = {row["garment_id"] for rows in training for row in rows}
        cases = [row for row in candidates
                 if row["identity_id"] not in seen_people and row["garment_id"] not in seen_garments]
    cases = sorted(cases, key=lambda row: row["case_id"])[:limit]
    if not cases:
        raise ValueError(f"No common female {split} cases for the selected experiments.")
    return cases


def test_inputs(args, architecture):
    manifest = PREPARED / "test.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines()]
    paths = {Path(row[key]) for row in rows for key in ("image_path", "control_path_0", "control_path_1")}
    config = tomllib.loads((PREPARED / "train.toml").read_text(encoding="utf-8-sig"))
    source = {
        "manifest": rows,
        "images": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)},
        "dataset_config": config,
        "vae": file_stamp(Path(args.vae)),
        "text_encoder": [file_stamp(path) for path in sorted(Path(args.text_encoder).parent.glob("model-*.safetensors"))],
        "face_detector": MODEL_SHA256,
        "model_version": args.model_version,
    }
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
    directory = OUTPUT / "inputs" / key
    directory.mkdir(parents=True, exist_ok=True)
    config_path, crops_path = directory / "test.toml", directory / "face-crops.json"
    config["datasets"][0].update(image_jsonl_file=manifest.as_posix(), cache_directory=directory.as_posix())
    width, height = config["general"]["resolution"]
    names = []
    for row in rows:
        key = Path(row["image_path"]).stem
        names.extend((f"{key}_{width:04}x{height:04}_{architecture}.safetensors",
                      f"{key}_{architecture}_te.safetensors"))
    with FileLock(directory / ".lock"):
        if not crops_path.exists():
            write_json(crops_path, detect_face_crops(manifest))
        if not config_path.exists():
            temporary = config_path.with_suffix(".tmp")
            temporary.write_text(toml.dumps(config), encoding="utf-8")
            temporary.replace(config_path)
        try:
            for name in names:
                with safe_open(directory / name, framework="numpy"):
                    pass
        except (OSError, SafetensorError) as error:
            print(f"Building the evaluation-only test cache ({type(error).__name__}).", flush=True)
            cache_test(config, directory, names, args)
    return config_path, crops_path


def cache_test(config, directory, names, args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    hub = ROOT / "models/.cache/hub"
    if (hub / "models--Qwen--Qwen3-4B/refs/main").is_file():
        env.update(HF_HUB_CACHE=str(hub), HF_HUB_OFFLINE="1")
    with tempfile.TemporaryDirectory(prefix=".encoding-", dir=directory) as temporary:
        staging = Path(temporary)
        config["datasets"][0]["cache_directory"] = staging.as_posix()
        config_path = staging / "test.toml"
        config_path.write_text(toml.dumps(config), encoding="utf-8")
        shared = ["--model_version", args.model_version, "--dataset_config", str(config_path),
                  "--device", "cuda", "--num_workers", "2"]
        for module, flags in (
            ("flux_2_cache_latents", ["--vae", args.vae, "--vae_dtype", "float32"]),
            ("flux_2_cache_text_encoder_outputs", ["--text_encoder", args.text_encoder, "--batch_size", "1"]),
        ):
            subprocess.run([sys.executable, "-m", f"musubi_tuner.{module}", *shared, *flags],
                           cwd=ROOT, env=env, check=True)
        for name in names:
            with safe_open(staging / name, framework="numpy"):
                pass
        for name in names:
            (staging / name).replace(directory / name)


def model_metadata(models):
    return [{
        "experiment": name, "step": checkpoint.global_step,
        "adapter": file_stamp(checkpoint.adapter) if checkpoint.adapter else None,
    } for name, checkpoint in models]


def prepare_split(split, rows, trainer, probe_args, args, model_info):
    split_args = copy(probe_args)
    if split == "test":
        split_args.dataset_config, split_args.face_crops = test_inputs(split_args, trainer.architecture)
        if split_args.arcface_weights is not None:
            weights_hash = file_sha256(split_args.arcface_weights)
            directory = split_args.face_crops.parent
            split_args.arcface_targets = directory / f"arcface-targets-{weights_hash[:16]}.safetensors"
            with FileLock(directory / ".lock"):
                if not split_args.arcface_targets.exists():
                    cache_arcface_targets(PREPARED / "test.jsonl", split_args.face_crops,
                                          split_args.arcface_weights, split_args.arcface_targets)
    else:
        split_args.dataset_config = PREPARED / "train.toml"
        split_args.face_crops = PREPARED / "face-crops.json"
    group, _, _ = trainer._build_dataset(split_args)
    manager = group.datasets[0].batch_manager
    indices = {}
    items = {}
    for index, (bucket, item) in enumerate(manager.bucket_batch_indices):
        entry = manager.buckets[bucket][item]
        indices[entry.item_key] = index
        items[entry.item_key] = entry
    records = read_json(Path(split_args.face_crops))["cases"]
    cases = [row for row in rows if trainer.face_targets[row["case_id"]] is not None]
    if not cases:
        raise ValueError(f"No valid target face crops on the selected {split} cases.")
    output = args.output_dir / split
    output.mkdir(parents=True, exist_ok=True)
    case_metadata = []
    for row in cases:
        case_id = row["case_id"]
        item = items[case_id]
        case_metadata.append({
            "case_id": case_id, "identity_id": row["identity_id"], "garment_id": row["garment_id"],
            "face": records[case_id], "latents": file_stamp(Path(item.latent_cache_path)),
            "text": file_stamp(Path(item.text_encoder_output_cache_path)),
        })
    protocol = {
        "split": split, "seed": args.seed, "noise_fractions": args.noise_fractions,
        "dit": file_stamp(Path(probe_args.dit)), "vae": file_stamp(Path(probe_args.vae)), "models": model_info,
        "skipped_missing_face": [row["case_id"] for row in rows if trainer.face_targets[row["case_id"]] is None],
        "cases": case_metadata,
    }
    if split_args.arcface_weights is not None:
        protocol["arcface"] = {
            "weights": file_stamp(split_args.arcface_weights), "targets": file_stamp(split_args.arcface_targets),
            "face_weight": split_args.face_loss_weight, "identity_weight": split_args.arcface_weight,
        }
    path = output / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError(f"{path} records a different comparison. Choose a fresh --output-dir.")
    if not path.exists():
        write_json(path, protocol)
    return manager, indices, cases, trainer.face_targets


def score_model(split, dataset, name, checkpoint, args, trainer, probe_args, accelerator, transformer):
    manager, indices, cases, targets = dataset
    trainer.face_targets = targets
    rows = []
    for case in cases:
        case_id = case["case_id"]
        batch = manager[indices[case_id]]
        latents = batch["latents"]
        digest = hashlib.sha256(f"{args.seed}:{split}:{case_id}".encode()).digest()
        seed = int.from_bytes(digest[:8], "little")
        noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(seed), dtype=latents.dtype)
        for fraction in args.noise_fractions:
            metrics = measure_probe(trainer, probe_args, accelerator, transformer, batch, noise, fraction, checkpoint.global_step)
            if not all(math.isfinite(value) for value in metrics.values()):
                raise ValueError(f"{split} {case_id}: non-finite face loss for {name} step {checkpoint.global_step}.")
            fields = metrics if probe_args.arcface_weights is not None else {"face_l1": metrics["face_l1"]}
            rows.append({
                "split": split, "experiment": name, "global_step": checkpoint.global_step,
                "local_step": checkpoint.local_step, "run": checkpoint.run, "case_id": case_id,
                "identity_id": case["identity_id"], "noise_seed": seed, "noise_fraction": fraction,
            } | fields)
    return rows


def summarize(results, output, seed):
    rows_by_model = {}
    summaries = []
    base = mean(float(row["face_l1"]) for row in results[0])
    for rows in results:
        first = rows[0]
        key = first["experiment"], int(first["global_step"])
        cases = defaultdict(list)
        for row in rows:
            cases[(row["identity_id"], row["case_id"])].append(float(row["face_l1"]))
        values = {case: mean(scores) for case, scores in cases.items()}
        rows_by_model[key] = values
        average = mean(values.values())
        summaries.append({
            "split": first["split"], "experiment": key[0], "global_step": key[1],
            "n_cases": len(cases), "n_people": len({person for person, _ in cases}), "n_probes": len(rows),
            "mean_face_l1": average, "delta_vs_base": average - base,
        })
    paired = []
    for (name, step), reference in rows_by_model.items():
        face = rows_by_model.get(("face-l1", step))
        if name in ("face-l1", "base") or face is None:
            continue
        by_person = defaultdict(list)
        for person, case_id in reference:
            by_person[person].append(face[person, case_id] - reference[person, case_id])
        delta = [value for group in by_person.values() for value in group]
        low, high = "", ""
        if len(by_person) > 1:
            # Keep all cases of a sampled person together and preserve case weighting.
            groups = list(by_person.values())
            sample = np.random.default_rng(seed).integers(len(groups), size=(5000, len(groups)))
            totals = np.array([sum(group) for group in groups])[sample].sum(axis=1)
            counts = np.array([len(group) for group in groups])[sample].sum(axis=1)
            low, high = np.quantile(totals / counts, [0.025, 0.975])
        paired.append({
            "split": results[0][0]["split"], "global_step": step, "reference": name,
            "n_cases": len(delta), "n_people": len(by_person), "face_l1_delta": mean(delta),
            "n_cases_improved": sum(value < 0 for value in delta), "person_bootstrap_95_low": low,
            "person_bootstrap_95_high": high,
        })
    write_rows(output / "metrics.csv", summaries)
    write_rows(output / "per-probe.csv", [row for rows in results for row in rows])
    if paired:
        write_rows(output / "paired-comparison.csv", paired)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", choices=(*EXPERIMENTS, *HISTORICAL), default=["female", "face-l1"])
    parser.add_argument("--steps", nargs="+", type=int, default=[800], help="Matched cumulative steps for every model.")
    parser.add_argument("--split", choices=("both", "train", "test"), default="both")
    parser.add_argument("--noise-fractions", nargs="+", type=float, default=[0.20, 0.40])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Limit each matched split for a quick check.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--check-only", action="store_true", help="Print model and split coverage without loading models.")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.seed < 0:
        parser.error("--limit must be positive and --seed must be nonnegative.")

    face_runs = [ROOT / "runs" / name for name in EXPERIMENTS["face-l1"]]
    _, face_plan = build_plan(*face_runs)
    probe_args = load_probe_args(face_runs[0])
    if any(not 0 < fraction <= probe_args.face_max_noise for fraction in args.noise_fractions):
        parser.error(f"--noise-fractions must be in (0, {probe_args.face_max_noise}].")
    args.noise_fractions = sorted(set(args.noise_fractions))
    models, training = plan_experiments(list(dict.fromkeys(args.experiments)), sorted(set(args.steps)), face_runs, face_plan)
    splits = ("train", "test") if args.split == "both" else (args.split,)
    cohorts = {split: matched_cases(split, training, args.limit) for split in splits}
    for name, checkpoint in models:
        print(f"{name:10} step {checkpoint.global_step:4}  {checkpoint.adapter or 'frozen base'}")
    for split, rows in cohorts.items():
        print(f"{split}: {len(rows)} matched cases across {len({row['identity_id'] for row in rows})} people.")
    if args.check_only:
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the FLUX.2 loss comparison.")

    trainer = FaceL1Trainer()
    trainer.handle_model_specific_args(probe_args)
    trainer.first_face_loss = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output_dir / ".lock", timeout=0):
        model_info = model_metadata(models)
        datasets = {split: prepare_split(split, rows, trainer, probe_args, args, model_info)
                    for split, rows in cohorts.items()}
        loaded_models = None
        for split, dataset in datasets.items():
            output = args.output_dir / split
            progress = output / "checkpoints"
            progress.mkdir(exist_ok=True)
            results = []
            for name, checkpoint in models:
                path = progress / f"{name}-{checkpoint.global_step:04}.csv"
                if path.exists():
                    rows = read_rows(path)
                    expected = [(case["case_id"], fraction) for case in dataset[2] for fraction in args.noise_fractions]
                    recorded = [(row["case_id"], float(row["noise_fraction"])) for row in rows]
                    if recorded != expected:
                        raise ValueError(f"Saved checkpoint scores do not match the probe plan in {path}.")
                else:
                    if loaded_models is None:
                        loaded_models = load_probe_models(trainer, probe_args, models[1][1].adapter)
                    accelerator, transformer, lora = loaded_models
                    lora.set_enabled(checkpoint.adapter is not None)
                    if checkpoint.adapter:
                        lora.load_state_dict(load_file(checkpoint.adapter))
                    rows = score_model(split, dataset, name, checkpoint, args, trainer, probe_args, accelerator, transformer)
                    write_rows(path, rows)
                results.append(rows)
                print(f"{split} {name} step {checkpoint.global_step}: "
                      f"face L1 {mean(float(row['face_l1']) for row in rows):.6f}", flush=True)
            summarize(results, output, args.seed)
            print(f"Wrote {split} scores to {output}", flush=True)


if __name__ == "__main__":
    main()
