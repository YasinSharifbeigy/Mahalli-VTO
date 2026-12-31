"""S3: do worn-style garment photos or a drape sentence fix robes? 28 renders on distilled Klein.

Run from D:\\Milad\\Training\\FLUX2:  .\\.venv\\Scripts\\python.exe eval\\s3-robes\\run.py
Add --check to prepare and validate the inputs without using the GPU.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from s34_common import DATA, R, find, prepare, render, sheet

FACE_L1 = R / "runs/tryon-r16-768x1024-female-face-l1/tryon-r16-768x1024-female-face-l1-step00000800.safetensors"
OLD = ("Dress the woman in image 1 in the traditional outfit from image 2. Give the dress a slightly puffy silhouette from "
       "the waist down. Keep her hair fully covered with a hijab, her arms covered to the wrists, and her legs covered to "
       "the ankles. Preserve her face, pose, and background.")
COVER = " Keep her arms, chest, and legs modestly covered. "
KEEP = "Keep her face, pose, and background."
# case: (person, garment, new prompt)
CASES = {
    "088-081-064": ("081", "064", "Dress the woman in image 1 in the outfit and pants from image 2. "
                    "Drape the wide, full-length chador over her head." + COVER + KEEP),
    "016-042-064": ("042", "064", "Dress the woman in image 1 in the outfit and pants from image 2 with a matching headscarf. "
                    "Drape the wide, full-length chador over her head." + COVER + KEEP),
    "018-042-042": ("042", "042", "Dress the woman in image 1 in the outfit and pants from image 2 with a matching headscarf. "
                    "Drape the long chador over her shoulder, down to the ankles." + COVER + KEEP),
    "082-077-039": ("077", "039", "Dress the woman in image 1 in the outfit and pants from image 2. "
                    "Drape the long chador over her shoulder, down to the ankles." + COVER
                    + "Keep her headwear, face, pose, and background."),
}

protocol = json.loads((R / "eval/tryon-r16-768x1024-female/test-metrics/renders/protocol.json").read_text(encoding="utf-8"))
seeds = {c["case_id"]: c["seed"] for c in protocol["cases"]}
assert FACE_L1.is_file(), FACE_L1

inputs = {}
for case, (person, garment, new) in CASES.items():
    worn = HERE / "worn" / f"{garment}.png"  # 039 has none: its flat photo already looks worn
    inputs[case] = dict(
        person=prepare(find(DATA / "persons", person), "person", HERE),
        flat=prepare(find(DATA / "garments", garment), "garment", HERE),
        worn=prepare(worn, "garment-worn", HERE) if worn.is_file() else None,
        target=prepare(find(DATA / "targets", case), "target", HERE),
        prompts={"old": OLD, "new": new}, seed=seeds.get(case, 42))
assert sum(v["worn"] is not None for v in inputs.values()) == 3, "worn photos 042.png and 064.png must be in eval/s3-robes/worn"
jobs = [(model, adapter, case, photo, style)
        for model, adapter in (("distilled", None), ("face-l1", FACE_L1))
        for case, v in inputs.items() for photo in ("flat", "worn") if v[photo] for style in ("old", "new")]
print(f"{len(jobs)} renders, about {len(jobs) * 35 // 60} minutes.")
if "--check" in sys.argv:
    sys.exit("Check passed. Nothing rendered.")

for number, (model, adapter, case, photo, style) in enumerate(jobs, 1):
    v = inputs[case]
    print(f"{number}/{len(jobs)}", end="", flush=True)
    render(HERE / model / f"{case}_{photo}_{style}.png", [v["person"], v[photo]], v["prompts"][style], v["seed"], adapter)
(HERE / "prompts.json").write_text(json.dumps({c: v["prompts"] for c, v in inputs.items()}, indent=1), encoding="utf-8")
for model in ("distilled", "face-l1"):
    rows = []
    for case, v in inputs.items():
        row = [(f"{case} person", v["person"]), ("flat garment", v["flat"])]
        row += [(f"{photo} photo, {style} prompt", HERE / model / f"{case}_{photo}_{style}.png" if v[photo] else None)
                for photo in ("flat", "worn") for style in ("old", "new")]
        rows.append(row + [("target", v["target"])])
    sheet(HERE / f"s3-{model}.jpg", rows)
print("done")
