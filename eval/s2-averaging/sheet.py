import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

R = Path("D:/Milad/Training/FLUX2")
OUT = R / "eval/s2-averaging"
cases = json.loads((R / "eval/tryon-r16-768x1024-female/test-metrics/renders/protocol.json").read_text(encoding="utf-8"))["cases"]
pick = ["068-048-021", "076-021-050", "080-077-027", "082-077-039", "088-081-064", "018-042-042"]
W, H = 240, 320
cols = [("800", lambda i: R / "eval/s1-distilled-klein/l1-800" / f"{i}.png"), ("900", lambda i: OUT / "l1-900" / f"{i}.png"),
        ("1000", lambda i: OUT / "l1-1000" / f"{i}.png"), ("average", lambda i: OUT / "avg" / f"{i}.png")]
sheet = Image.new("RGB", (W * 5, (H + 18) * len(pick)), "white")
draw = ImageDraw.Draw(sheet)
for y, cid in enumerate(pick):
    case = next(c for c in cases if c["case_id"] == cid)
    for x, (name, path) in enumerate(cols + [("target", lambda i: Path(case["ground_truth"]))]):
        sheet.paste(ImageOps.contain(Image.open(path(cid)).convert("RGB"), (W, H)), (x * W, y * (H + 18) + 18))
        draw.text((x * W + 3, y * (H + 18) + 3), f"{cid} {name}", fill="red")
sheet.save(OUT / "s2-comparison.jpg", quality=88)
