"""Prepare fixed-size Musubi train and test splits with disjoint people and garments."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import toml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SIZE = (768, 1024)
TARGET_CORRECTIONS = {
    "059-106-081.png": "101-106-081.png",
    "101-052-025.png": "059-052-025.png",
}


@dataclass(frozen=True)
class Triplet:
    target: Path
    person: Path
    garment: Path
    caption: str
    identity_id: str
    garment_id: str


def read_aliases(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    aliases = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(aliases, dict) or any(
        not isinstance(value, str) or not value.strip() for value in aliases.values()
    ):
        raise ValueError(f"Expected a JSON object mapping file stems to group IDs in {path}")
    if any(value != key and aliases.get(value, value) != value for key, value in aliases.items()):
        raise ValueError(f"Map each alias directly to its final group ID in {path}")
    return aliases


def load_triplets(
    manifest: Path, identity_aliases: dict[str, str], garment_aliases: dict[str, str]
) -> list[Triplet]:
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array in {manifest}")

    triplets = []
    targets = set()
    sources = {}
    required = ("target", "person", "garment", "caption")
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip() for key in required
        ):
            raise ValueError(f"Row {index} needs a target, a person, a garment, and a caption")
        target, person, garment = (
            (manifest.parent / row[role]).resolve() for role in ("target", "person", "garment")
        )
        if target.stem.lower().endswith("v2"):
            continue
        if not target.is_file() and target.name in TARGET_CORRECTIONS:
            target = target.with_name(TARGET_CORRECTIONS[target.name])
        photo_id, *reference_ids = target.stem.split("-")
        if not photo_id.isdecimal() or reference_ids != [person.stem, garment.stem]:
            raise ValueError(f"Row {index}: target ID does not match its references: {target.name}")
        if target.stem in targets:
            raise ValueError(f"Duplicate target ID: {target.stem}")
        targets.add(target.stem)
        for role, path in (("target", target), ("person", person), ("garment", garment)):
            if not path.is_file():
                raise FileNotFoundError(f"Row {index}: {role} image missing: {path}")
            if sources.setdefault((role, path.stem), path) != path:
                raise ValueError(f"Multiple {role} images use the stem {path.stem}")

        triplets.append(Triplet(
            target, person, garment, row["caption"],
            identity_aliases.get(person.stem, person.stem),
            garment_aliases.get(garment.stem, garment.stem),
        ))
    return triplets


def split_triplets(
    triplets: list[Triplet], test_plan: Path, *, reference: list[Triplet] | None = None,
) -> tuple[dict[str, list[Triplet]], list[Triplet]]:
    case_ids = json.loads(test_plan.read_text(encoding="utf-8-sig"))
    if not isinstance(case_ids, list) or not case_ids or any(not isinstance(case, str) for case in case_ids):
        raise ValueError(f"Expected a list of test case IDs in {test_plan}")
    if len(set(case_ids)) != len(case_ids):
        raise ValueError(f"Duplicate test case IDs in {test_plan}")

    population = triplets if reference is None else reference
    by_id = {triplet.target.stem: triplet for triplet in population}
    if reference is not None:
        for triplet in triplets:
            original = by_id.get(triplet.target.stem)
            if original is None or (triplet.identity_id, triplet.garment_id) != (
                original.identity_id, original.garment_id,
            ):
                raise ValueError(f"{triplet.target.stem} does not match the split reference's person and garment.")
    missing = set(case_ids) - by_id.keys()
    if missing:
        raise ValueError(f"Test cases missing from the source manifest: {', '.join(sorted(missing))}")
    test_anchors = [by_id[case] for case in case_ids]
    test_people = {triplet.identity_id for triplet in test_anchors}
    test_garments = {triplet.garment_id for triplet in test_anchors}

    splits = {"train": [], "test": []}
    excluded = []
    for triplet in triplets:
        held_out_person = triplet.identity_id in test_people
        held_out_garment = triplet.garment_id in test_garments
        if held_out_person != held_out_garment:
            excluded.append(triplet)
        else:
            splits["test" if held_out_person else "train"].append(triplet)
    if not splits["train"]:
        raise ValueError("The test plan leaves no eligible training pairs.")
    if not splits["test"]:
        raise ValueError("The test plan leaves no eligible test pairs in this dataset view.")
    return splits, excluded


def prepare_image(source: Path, role: str, staging: Path, output: Path) -> str:
    relative = Path("images") / role / f"{source.stem}.png"
    destination = staging / relative
    if not destination.exists():
        fill = (255, 255, 255) if role == "garment" else (127, 127, 127)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as image:
            oriented = ImageOps.exif_transpose(image).convert("RGBA")
            rgb = Image.new("RGB", oriented.size, fill)
            rgb.paste(oriented, mask=oriented.getchannel("A"))
        prepared = ImageOps.pad(rgb, SIZE, method=Image.Resampling.LANCZOS, color=fill)
        prepared.save(destination, compress_level=3)
    return (output / relative).as_posix()


def write_dataset(
    splits: dict[str, list[Triplet]], excluded: list[Triplet], staging: Path, output: Path
) -> None:
    train_garments = {triplet.garment_id for triplet in splits["train"]}
    for split, triplets in splits.items():
        index_rows = []
        with (staging / f"{split}.jsonl").open("w", encoding="utf-8") as manifest:
            for triplet in triplets:
                sample = {
                    "image_path": prepare_image(triplet.target, "target", staging, output),
                    "control_path_0": prepare_image(triplet.person, "person", staging, output),
                    "control_path_1": prepare_image(triplet.garment, "garment", staging, output),
                    "caption": triplet.caption,
                }
                manifest.write(json.dumps(sample, ensure_ascii=False) + "\n")
                case_id = triplet.target.stem
                index_rows.append({
                    "case_id": case_id,
                    "identity_id": triplet.identity_id,
                    "garment_id": triplet.garment_id,
                    "unseen_garment": int(triplet.garment_id not in train_garments),
                    "seed": 42000 + int(case_id.split("-", 1)[0]),
                    "source_target": triplet.target.as_posix(),
                    "source_person": triplet.person.as_posix(),
                    "source_garment": triplet.garment.as_posix(),
                    **sample,
                })
        with (staging / f"{split}-index.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(index_rows[0]))
            writer.writeheader()
            writer.writerows(index_rows)

    if excluded:
        with (staging / "excluded-cross-split.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("case_id", "identity_id", "garment_id", "source_target"))
            for triplet in excluded:
                writer.writerow((triplet.target.stem, triplet.identity_id, triplet.garment_id, triplet.target.as_posix()))

    dataset_config = {
        "general": {"resolution": list(SIZE), "batch_size": 1, "num_repeats": 1, "enable_bucket": False},
        "datasets": [{
            "image_jsonl_file": (output / "train.jsonl").as_posix(),
            "cache_directory": (output / "cache" / "train").as_posix(),
            "control_resolution": list(SIZE),
            "no_resize_control": True,
        }],
    }
    (staging / "train.toml").write_text(toml.dumps(dataset_config), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "dataset.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "prepared-768x1024-prompts3")
    parser.add_argument("--test-plan", type=Path, default=ROOT / "configs" / "prompts2-test.json",
                        help="JSON list of test case IDs defining the held-out people and garments")
    parser.add_argument("--split-reference", type=Path,
                        help="Full source manifest to use when applying the shared split to a filtered manifest")
    parser.add_argument("--identity-aliases", type=Path, help="JSON mapping person file stems to identity IDs")
    parser.add_argument("--garment-aliases", type=Path, help="JSON mapping garment file stems to garment IDs")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a fresh prepared dataset directory: {output}")
    identity_aliases = read_aliases(args.identity_aliases)
    garment_aliases = read_aliases(args.garment_aliases)
    triplets = load_triplets(args.manifest.resolve(), identity_aliases, garment_aliases)
    reference = None
    if args.split_reference:
        reference = load_triplets(args.split_reference.resolve(), identity_aliases, garment_aliases)
    splits, excluded = split_triplets(triplets, args.test_plan, reference=reference)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary).resolve() / "prepared"
        if staging.parent.parent != output.parent:
            raise ValueError(f"Unexpected staging directory: {staging}")
        staging.mkdir()
        write_dataset(splits, excluded, staging, output)
        staging.rename(output)

    train_garments = {triplet.garment_id for triplet in splits["train"]}
    for split, rows in splits.items():
        identities = {triplet.identity_id for triplet in rows}
        unseen = sum(triplet.garment_id not in train_garments for triplet in rows)
        print(f"{split}: {len(rows)} triplets, {len(identities)} identities, {unseen} triplets with unseen garments")
    print(f"Excluded {len(excluded)} cross-split triplets.")
    print(f"Prepared dataset: {output}")


if __name__ == "__main__":
    main()
