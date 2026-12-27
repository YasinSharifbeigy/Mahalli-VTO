"""Score the female-only LoRAs on saved previews or the full test split."""

import argparse
import csv
import importlib.util
import json
import re
import sys
import tomllib
from dataclasses import dataclass
from importlib.machinery import PathFinder
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageChops
from safetensors import safe_open

from render_female_test import check_image, image_path, inference_protocol, render_test

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "female": ("tryon-r16-768x1024-female", "tryon-r16-768x1024-female-to600"),
    "face-l1": ("tryon-r16-768x1024-female-face-l1", "tryon-r16-768x1024-female-face-l1-to1000"),
}
ARCFACE_RUN = ROOT / "runs/tryon-r16-768x1024-female-face-l1-arcface"
TEST_OUTPUT = ROOT / "eval/tryon-r16-768x1024-female/test-metrics"
TEST_INDEX = ROOT / "data/prepared-768x1024-female/test-index.csv"


@dataclass(frozen=True)
class Checkpoint:
    directory: Path
    run: str
    local_step: int
    global_step: int

    @property
    def adapter(self) -> Path | None:
        if self.global_step == 0:
            return None
        return self.directory.parent.parent / f"{self.run}-step{self.local_step:08d}.safetensors"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def option(arguments: list[str], key: str) -> str:
    return arguments[arguments.index(key) + 1]


def saved_steps(path: Path) -> int:
    with safe_open(path, framework="numpy") as weights:
        return int(weights.metadata()["ss_steps"])


def training_stage(run: Path, arguments: list[str], offset: int, *, stop_at: int | None = None) -> list[Checkpoint]:
    config = tomllib.loads((run / "train-config.toml").read_text(encoding="utf-8-sig"))
    budget = int(option(arguments, "--max_train_steps")) if "--max_train_steps" in arguments else config["max_train_steps"]
    if stop_at is None and saved_steps(run / f"{run.name}.safetensors") != budget:
        raise ValueError(f"{run.name} did not finish its {budget} planned updates.")
    if stop_at is not None and not 0 < stop_at <= budget:
        raise ValueError(f"Resume step {stop_at} falls outside {run.name}'s training budget.")
    stages = []
    interval = config["save_every_n_steps"]
    for step in range(interval, (stop_at if stop_at is not None else budget) + 1, interval):
        tag = f"step{step:08d}"
        if saved_steps(run / f"{run.name}-{tag}.safetensors") != step:
            raise ValueError(f"Checkpoint metadata disagrees with {run.name}/{tag}.")
        stages.append(Checkpoint(run / "previews" / tag, run.name, step, offset + step))
    return stages


def build_plan(first_run: Path, resumed_run: Path) -> tuple[list[dict], list[Checkpoint]]:
    first = read_json(first_run / "invocation.json")
    resumed = read_json(resumed_run / "invocation.json")
    if Path(first["prepared_directory"]).resolve() != Path(resumed["prepared_directory"]).resolve():
        raise ValueError("The two stages use different prepared datasets.")
    first_args, resumed_args = first["command_arguments"], resumed["command_arguments"]
    for key in ("--dit", "--vae", "--text_encoder"):
        if Path(option(first_args, key)).resolve() != Path(option(resumed_args, key)).resolve():
            raise ValueError(f"The two stages use different {key} settings.")
    if option(first_args, "--mixed_precision") != option(resumed_args, "--mixed_precision"):
        raise ValueError("The two stages use different mixed precision settings.")
    state = Path(option(resumed_args, "--resume"))
    if state.parent.resolve() != first_run.resolve() or not state.name.endswith("-state"):
        raise ValueError(f"The second stage did not resume from the first stage: {state}")
    offset = saved_steps(state.with_name(state.name.removesuffix("-state") + ".safetensors"))
    original = training_stage(first_run, first_args, 0, stop_at=offset)
    if not original or offset != original[-1].global_step:
        raise ValueError("The resume step does not match the first run's checkpoint cadence.")
    continuation = training_stage(resumed_run, resumed_args, offset)

    cases = read_json(first_run / "previews/test-cases.json")
    other_cases = read_json(resumed_run / "previews/test-cases.json")
    ids = {case["case_id"] for case in cases}
    if len(cases) < 2 or len(ids) != len(cases):
        raise ValueError("Preview evaluation requires at least two unique paired cases.")
    if len(other_cases) != len(cases) or {row["case_id"]: row for row in cases} != {
        row["case_id"]: row for row in other_cases
    }:
        raise ValueError("The preview cases, prompts, seeds, or inference settings differ across stages.")
    base = Checkpoint(first_run / "previews/base", "base", 0, 0)
    return cases, [base, *original, *continuation]


def experiment_plan(experiment: str):
    if experiment == "arcface":
        args = read_json(ARCFACE_RUN / "invocation.json")["command_arguments"]
        cases = read_json(ARCFACE_RUN / "previews/test-cases.json")
        if len(cases) < 2 or len({case["case_id"] for case in cases}) != len(cases):
            raise ValueError("Preview evaluation requires at least two unique paired cases.")
        base = Checkpoint(ARCFACE_RUN / "previews/base", "base", 0, 0)
        return ARCFACE_RUN, None, cases, [base, *training_stage(ARCFACE_RUN, args, 0)]
    first, resumed = (ROOT / "runs" / name for name in EXPERIMENTS[experiment])
    cases, checkpoints = build_plan(first, resumed)
    return first, resumed, cases, checkpoints


def read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def read_generated(directory: Path, cases: list[dict], targets: list[Image.Image]) -> list[Image.Image]:
    ids = {case["case_id"] for case in cases}
    present = {path.stem for path in directory.glob("*.png")}
    if present != ids:
        raise ValueError(f"Preview files differ from the case plan in {directory}. "
                         f"Missing: {sorted(ids - present)}. Extra: {sorted(present - ids)}.")
    generated = []
    for case, truth in zip(cases, targets, strict=True):
        path = directory / f'{case["case_id"]}.png'
        width, height = case["width"], case["height"]
        expected = (2 * width + 12, height + 44)
        panel = read_rgb(path)
        if truth.size != (width, height) or panel.size != expected:
            raise ValueError(f"Unexpected image size for {path}. Expected comparison panel {expected}.")
        if ImageChops.difference(panel.crop((width + 12, 44, expected[0], expected[1])), truth).getbbox():
            raise ValueError(f"The right-hand panel differs from the prepared target in {path}.")
        generated.append(panel.crop((0, 44, width, height + 44)))
    return generated


def test_cases(preview_cases: list[dict], run: dict) -> list[dict]:
    if Path(run["prepared_directory"]).resolve() != TEST_INDEX.parent.resolve():
        raise ValueError(f"{TEST_INDEX} does not belong to the female run.")
    settings = ("width", "height", "sample_steps", "guidance_scale")
    preview_settings = {key: preview_cases[0][key] for key in settings}
    if any(any(case[key] != preview_settings[key] for key in settings) for case in preview_cases):
        raise ValueError("The previews use mixed inference settings.")
    with TEST_INDEX.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    cases = {}
    for row in rows:
        case_id = row["case_id"]
        if not re.fullmatch(r"\d+-\d+-\d+", case_id) or case_id in cases:
            raise ValueError(f"Invalid or duplicate test case ID: {case_id}")
        controls = [row["control_path_0"], row["control_path_1"]]
        for value in [row["image_path"], *controls]:
            with Image.open(value) as image:
                if image.size != (preview_settings["width"], preview_settings["height"]):
                    raise ValueError(f"Unexpected prepared image size {image.size} in {value}.")
        cases[case_id] = {
            "case_id": case_id, "ground_truth": row["image_path"], "control_image_path": controls,
            "prompt": row["caption"], "seed": int(row["seed"]), **preview_settings,
        }
    if any(cases.get(case["case_id"]) != case for case in preview_cases):
        raise ValueError("Saved preview inputs or settings differ from their rows in the test index.")
    return list(cases.values())


def check_render_protocol(protocol_path: Path, protocol: dict) -> None:
    saved = read_json(protocol_path)
    for previous, current in zip(saved["base_weights"], protocol["base_weights"], strict=True):
        if Path(previous["path"]).resolve() == Path(current["path"]).resolve():
            previous["path"] = current["path"]
    if saved != protocol:
        raise ValueError(f"Inference settings differ from {protocol_path}.")


def check_shared_base(render_root: Path, protocol: dict) -> None:
    check_render_protocol(render_root / "protocol.json", protocol)
    for case in protocol["cases"]:
        check_image(image_path(render_root, 0, case["case_id"]), case)


def fid(reference: np.ndarray, generated: np.ndarray) -> float:
    """FID calculated from sample-covariance factors for small image sets."""
    mean_delta = reference.mean(axis=0) - generated.mean(axis=0)
    a = (reference - reference.mean(axis=0)) / np.sqrt(len(reference) - 1)
    b = (generated - generated.mean(axis=0)) / np.sqrt(len(generated) - 1)
    # The covariance cross term is the nuclear norm of the cross-product
    # between these two centered feature matrices.
    cross = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    value = np.square(mean_delta).sum() + np.square(a).sum() + np.square(b).sum() - 2 * cross
    return float(max(0.0, value))


def write_rows(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def check_metric_dependencies(args) -> None:
    if args.metric_cache is not None:
        cache = str(args.metric_cache.resolve(strict=True))
        if cache not in sys.path:
            sys.path.insert(0, cache)
    required = ("lpips.lpips", "pytorch_fid.inception", "scipy.linalg")
    missing = []
    for module in required:
        package = importlib.util.find_spec(module.split(".", 1)[0])
        if (package is None or package.origin is None or package.submodule_search_locations is None
                or PathFinder.find_spec(module, package.submodule_search_locations) is None):
            missing.append(module)
    if missing:
        raise SystemExit(
            f"Missing metric packages ({', '.join(missing)}). Install lpips==0.1.4 and pytorch-fid==0.3.0 "
            "in the project venv or pass the existing --metric-cache directory."
        )


def evaluate(cases, checkpoints, rendered, targets, args, reference_step: int = 500) -> None:
    check_metric_dependencies(args)
    import torch
    from torchvision.transforms.functional import to_tensor
    import lpips
    from pytorch_fid.inception import InceptionV3

    if args.metric_cache is not None:
        torch.hub.set_dir(str(args.metric_cache.resolve() / "weights/hub"))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use --device cpu.")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    perceptual = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    def features(images):
        vectors = [inception(batch.to(device))[0].flatten(1).cpu().numpy() for batch in images.split(2)]
        return np.concatenate(vectors).astype(np.float64)

    summaries = []
    per_case = []
    with torch.inference_mode():
        truth = torch.stack([to_tensor(image) for image in targets])
        truth_features = features(truth)
        for checkpoint, predictions in zip(checkpoints, rendered, strict=True):
            images = torch.stack([to_tensor(image) for image in predictions])
            distances = []
            for prediction, target in zip(images.split(2), truth.split(2), strict=True):
                distances.extend(perceptual(prediction.to(device), target.to(device), normalize=True).flatten().tolist())
            score_fid = fid(truth_features, features(images))
            summary = {
                "global_step": checkpoint.global_step,
                "run": checkpoint.run,
                "local_step": checkpoint.local_step,
                "n_pairs": len(cases),
                "mean_lpips_alex": mean(distances),
                "fid": score_fid,
            }
            summaries.append(summary)
            for case, value in zip(cases, distances, strict=True):
                per_case.append({"global_step": checkpoint.global_step, "run": checkpoint.run,
                                 "case_id": case["case_id"], "lpips_alex": value})
            label = f"Step {checkpoint.global_step:>4}" if checkpoint.global_step else "Base     "
            print(f"{label}  LPIPS {summary['mean_lpips_alex']:.4f}  FID {score_fid:.2f}", flush=True)

    base = summaries[0]
    reference = next((row for row in summaries if row["global_step"] == reference_step), None)
    for row in summaries:
        for metric in ("mean_lpips_alex", "fid"):
            row[f"{metric}_delta_vs_base"] = row[metric] - base[metric]
            if reference is not None:
                row[f"{metric}_delta_vs_step{reference_step}"] = row[metric] - reference[metric]
    base_lpips = {row["case_id"]: row["lpips_alex"] for row in per_case if row["global_step"] == 0}
    for row in per_case:
        row["lpips_delta_vs_base"] = row["lpips_alex"] - base_lpips[row["case_id"]]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "metrics.csv", summaries)
    write_rows(args.output_dir / "per-case-lpips.csv", per_case)
    print(f"Saved metrics for {len(summaries)} model variants to {args.output_dir}")
    print(f"Scores use {len(cases)} paired images per model. Treat the small-sample FID as descriptive.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, "arcface"), default="female")
    parser.add_argument("--split", choices=("preview", "test"), default="preview")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", nargs="+", type=int, help="Select cumulative checkpoint steps. The base is always included.")
    parser.add_argument("--blocks-to-swap", type=int, choices=range(14), default=0, metavar="0–13",
                        help="DiT block swapping for full-test rendering")
    parser.add_argument("--reuse-base", action="store_true",
                        help="Use the existing female-only full-test base renders if their protocol matches")
    parser.add_argument("--metric-cache", type=Path, help="Reuse an existing local metric package and Torch weight directory")
    parser.add_argument("--check-only", action="store_true", help="Validate the runs and images without computing scores")
    args = parser.parse_args()
    if args.reuse_base and args.split != "test":
        parser.error("--reuse-base requires --split test.")
    first_run, resumed_run, cases, checkpoints = experiment_plan(args.experiment)
    reference_step = max(item.global_step for item in checkpoints if item.run == first_run.name)
    experiment_output = ROOT / "eval" / first_run.name
    if args.steps:
        selected = set(args.steps)
        unknown = selected - {item.global_step for item in checkpoints[1:]}
        if unknown:
            parser.error(f"Unknown cumulative checkpoint steps: {', '.join(map(str, sorted(unknown)))}.")
        checkpoints = [item for item in checkpoints if item.global_step == 0 or item.global_step in selected]

    if args.split == "test":
        args.output_dir = args.output_dir or experiment_output / "test-metrics"
        run = read_json(first_run / "invocation.json")
        cases = test_cases(cases, run)
        render_root = args.output_dir / "renders"
        run_args = run["command_arguments"]
        protocol = inference_protocol(
            cases, Path(option(run_args, "--dit")), Path(option(run_args, "--vae")),
            Path(option(run_args, "--text_encoder")), args.blocks_to_swap,
        )
        base_root = TEST_OUTPUT / "renders" if args.reuse_base else render_root
        models = {item.global_step: item.adapter for item in checkpoints}
        if args.reuse_base:
            check_shared_base(base_root, protocol)
            print(f"Reusing {len(cases)} frozen-base renders from {base_root}.", flush=True)
        render_models = {step: model for step, model in models.items() if step or not args.reuse_base}
        pending = 0
        for step in render_models:
            for case in cases:
                path = image_path(render_root, step, case["case_id"])
                if path.is_file():
                    check_image(path, case)
                else:
                    pending += 1
        print(f"Full test: {len(cases)} pairs across {len(models)} models, {pending} renders pending.", flush=True)
        if args.check_only:
            return
        check_metric_dependencies(args)
        render_test(ROOT, render_root, protocol, render_models)
        targets = [read_rgb(Path(case["ground_truth"])) for case in cases]
        rendered = (
            [read_rgb(image_path(render_root if item.global_step else base_root, item.global_step, case["case_id"]))
             for case in cases]
            for item in checkpoints
        )
    else:
        args.output_dir = args.output_dir or experiment_output / "checkpoint-metrics"
        targets = [read_rgb(Path(case["ground_truth"])) for case in cases]
        rendered = [read_generated(checkpoint.directory, cases, targets) for checkpoint in checkpoints]
        if resumed_run is not None:
            resumed_base = read_generated(resumed_run / "previews/base", cases, targets)
            if any(ImageChops.difference(a, b).getbbox() for a, b in zip(rendered[0], resumed_base, strict=True)):
                raise ValueError("The two saved base preview sets are not pixel-identical.")
        print(f"Validated {len(cases)} paired cases, one common base, and cumulative steps "
              f"{', '.join(str(checkpoint.global_step) for checkpoint in checkpoints[1:])}.")
    if not args.check_only:
        if args.steps:
            selected = "-".join(str(item.global_step) for item in checkpoints[1:])
            args.output_dir = args.output_dir / f"steps-{selected}"
        evaluate(cases, checkpoints, rendered, targets, args, reference_step)


if __name__ == "__main__":
    main()
