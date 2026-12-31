"""S2: element-wise mean of the Face L1 adapters at cumulative steps 800, 900 and 1,000."""
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

R = Path(__file__).resolve().parents[2]
A = R / "runs/tryon-r16-768x1024-female-face-l1/tryon-r16-768x1024-female-face-l1-step00000800.safetensors"
B = R / "runs/tryon-r16-768x1024-female-face-l1-to1000/tryon-r16-768x1024-female-face-l1-to1000-step00000100.safetensors"
C = R / "runs/tryon-r16-768x1024-female-face-l1-to1000/tryon-r16-768x1024-female-face-l1-to1000-step00000200.safetensors"

weights = [load_file(p) for p in (A, B, C)]
assert weights[0].keys() == weights[1].keys() == weights[2].keys()
mean = {}
for key, first in weights[0].items():
    stack = torch.stack([w[key].float() for w in weights])
    assert not key.endswith("alpha") or bool((stack == stack[0]).all()), key
    mean[key] = stack.mean(0).to(first.dtype)
with safe_open(A, framework="pt") as f:
    meta = dict(f.metadata() or {})
meta.pop("sshs_model_hash", None)
meta.pop("sshs_legacy_hash", None)
meta["ss_averaged_steps"] = "800,900,1000"
save_file(mean, R / "eval/s2-averaging/l1-avg-800-900-1000.safetensors", metadata=meta)
for name, w in zip(("900", "1000"), weights[1:]):
    a = torch.cat([v.float().flatten() for v in weights[0].values()])
    b = torch.cat([w[k].float().flatten() for k in weights[0]])
    print(f"relative change 800 -> {name}: {((b - a).norm() / a.norm()).item():.4f}")
print(f"saved {len(mean)} tensors, dtype {next(iter(mean.values())).dtype}")
