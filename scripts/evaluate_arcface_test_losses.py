"""Score the ArcFace run's held-out training objective and combine full-test metrics."""

import argparse
import math
from pathlib import Path
from statistics import mean

import torch
from filelock import FileLock
from safetensors.torch import load_file

from compare_face_l1 import model_metadata, prepare_split, read_rows, score_model
from evaluate_female_checkpoints import ARCFACE_RUN, ROOT, TEST_INDEX, experiment_plan, write_rows
from measure_face_l1_checkpoints import load_probe_args, load_probe_models
from train_face_l1 import FaceL1Trainer

OUTPUT = ROOT / "eval" / ARCFACE_RUN.name / "test-metrics"
NOISE_FRACTIONS = [0.20, 0.40]
LOSS_FIELDS = ("total_loss", "flow_mse", "face_l1", "arcface_loss")


def combine_metrics(output, summaries):
    image_scores = {int(row["global_step"]): row for row in read_rows(output / "metrics.csv")}
    identity_scores = {
        (row["experiment"], int(row["global_step"])): row
        for row in read_rows(output / "identity-metrics.csv")
    }
    rows = []
    for loss in summaries:
        step, count = loss["global_step"], loss["n_pairs"]
        image = image_scores[step]
        identity = identity_scores[loss["experiment"], step]
        if {int(image["n_pairs"]), int(identity["n_pairs"]), int(identity["n_render_face_l1"])} != {count}:
            raise ValueError(f"Step {step}: the render and loss metrics cover different test counts.")
        rows.append(loss | {
            "fid": float(image["fid"]), "mean_lpips_alex": float(image["mean_lpips_alex"]),
            "mean_render_face_l1": float(identity["mean_render_face_l1"]),
            "mean_arcface_similarity_to_source": identity["mean_source_cosine"],
            "n_arcface_scored": int(identity["n_scored"]),
        })
    write_rows(output / "all-metrics.csv", rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--check-only", action="store_true", help="Validate held-out inputs without scoring.")
    args = parser.parse_args()
    output = args.output_dir
    args.output_dir = output / "loss-probe"
    args.seed = 42
    args.noise_fractions = NOISE_FRACTIONS

    run, _, _, checkpoints = experiment_plan("arcface")
    models = [("base" if item.global_step == 0 else "arcface", item) for item in checkpoints]
    cases = sorted(read_rows(TEST_INDEX), key=lambda row: row["case_id"])
    probe_args = load_probe_args(run)
    if max(NOISE_FRACTIONS) > probe_args.face_max_noise:
        raise ValueError("An evaluation probe falls outside the trained face-loss noise range.")
    trainer = FaceL1Trainer()
    trainer.handle_model_specific_args(probe_args)
    trainer.first_face_loss = False

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output_dir / ".lock", timeout=0):
        dataset = prepare_split("test", cases, trainer, probe_args, args, model_metadata(models))
        if {row["case_id"] for row in cases} != trainer.identity_targets.keys():
            raise ValueError("The ArcFace loss requires one reference embedding for every test pair.")
        print(f"Full test losses: {len(cases)} pairs, {len(NOISE_FRACTIONS)} noise levels, "
              f"{len(models)} models including the base.", flush=True)
        if args.check_only:
            return

        progress = args.output_dir / "test" / "checkpoints"
        progress.mkdir(exist_ok=True)
        expected = [(case["case_id"], fraction) for case in cases for fraction in NOISE_FRACTIONS]
        loaded_models = None
        summaries, details = [], []
        for name, checkpoint in models:
            step = checkpoint.global_step
            path = progress / f"{step:04d}.csv"
            if path.exists():
                rows = read_rows(path)
            else:
                if loaded_models is None:
                    loaded_models = load_probe_models(trainer, probe_args, checkpoints[1].adapter)
                accelerator, transformer, lora = loaded_models
                lora.set_enabled(checkpoint.adapter is not None)
                if checkpoint.adapter:
                    lora.load_state_dict(load_file(checkpoint.adapter))
                rows = score_model("test", dataset, name, checkpoint, args, trainer, probe_args,
                                   accelerator, transformer)
                write_rows(path, rows)
            recorded = [(row["case_id"], float(row["noise_fraction"])) for row in rows]
            if recorded != expected or any(int(row["global_step"]) != step for row in rows):
                raise ValueError(f"Scores for step {step} do not match the held-out probe plan.")
            metrics = {f"mean_{field}": mean(float(row[field]) for row in rows) for field in LOSS_FIELDS}
            if not all(math.isfinite(value) for value in metrics.values()):
                raise ValueError(f"Step {step} produced a non-finite held-out loss.")
            summaries.append({"global_step": step, "experiment": name, "n_pairs": len(cases),
                              "n_probes": len(rows)} | metrics)
            details.extend(rows)
            print(f"{name} step {step}: total loss {metrics['mean_total_loss']:.6f}, "
                  f"face L1 {metrics['mean_face_l1']:.6f}, ArcFace loss {metrics['mean_arcface_loss']:.6f}", flush=True)

        write_rows(output / "loss-metrics.csv", summaries)
        write_rows(output / "per-probe-loss.csv", details)
        combine_metrics(output, summaries)
    print(f"Wrote {output / 'all-metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
