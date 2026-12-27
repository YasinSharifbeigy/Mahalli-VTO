"""Differentiable face alignment and a frozen, fused-BatchNorm ArcFace R50.

The backbone layout follows Py-Feat's MIT-licensed fused iResNet.
Copyright (c) 2022 Jin Hyun Cheong, Tiankang Xie, Sophie Byrne, Eshin Jolly, Luke Chang.
The pretrained weights carry separate InsightFace research-use terms.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

CHIP_SIZE = 112
EMBEDDING_SIZE = 512
ALIGNMENT = "yunet-five-point-arcface-112-v1"
# InsightFace's five-point template, in 112 x 112 pixel coordinates.
TEMPLATE = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
])


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, channels, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.prelu = nn.PReLU(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1)
        self.downsample = nn.Conv2d(in_channels, channels, 1, stride=stride) if stride != 1 else None

    def forward(self, image):
        residual = image if self.downsample is None else self.downsample(image)
        features = self.bn1(image)
        features = self.prelu(self.conv1(features))
        return self.conv2(features) + residual


class ArcFaceR50(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.prelu = nn.PReLU(64)
        previous = 64
        for stage, (channels, count) in enumerate(((64, 3), (128, 4), (256, 14), (512, 3)), 1):
            blocks = [ResidualBlock(previous, channels, 2)]
            blocks.extend(ResidualBlock(channels, channels, 1) for _ in range(count - 1))
            self.add_module(f"layer{stage}", nn.Sequential(*blocks))
            previous = channels
        self.bn2 = nn.BatchNorm2d(512)
        self.fc = nn.Linear(512 * 7 * 7, EMBEDDING_SIZE)
        self.features = nn.BatchNorm1d(EMBEDDING_SIZE)

    def forward(self, image):
        features = self.prelu(self.conv1(image))
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            features = layer(features)
        return self.features(self.fc(self.bn2(features).flatten(1)))


def load_arcface(path: Path) -> ArcFaceR50:
    model = ArcFaceR50()
    model.load_state_dict(load_file(path), strict=True)
    return model.eval().requires_grad_(False)


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def alignment_theta(landmarks, width: int, height: int) -> torch.Tensor:
    """Fit a similarity transform and convert its inverse to affine_grid coordinates."""
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("ArcFace alignment needs five finite landmarks.")
    x, y = points.T
    design = np.zeros((10, 4))
    design[0::2] = np.column_stack((x, -y, np.ones(5), np.zeros(5)))
    design[1::2] = np.column_stack((y, x, np.zeros(5), np.ones(5)))
    (a, b, tx, ty), _, rank, _ = np.linalg.lstsq(design, TEMPLATE.ravel(), rcond=None)
    if rank != 4 or np.hypot(a, b) < 1e-6:
        raise ValueError("Degenerate facial landmarks.")
    native_to_chip = np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])
    # Pixel centers under align_corners=False.
    native_pixels = np.array([[width / 2, 0, (width - 1) / 2], [0, height / 2, (height - 1) / 2], [0, 0, 1]])
    half = CHIP_SIZE / 2
    chip_pixels = np.array([[half, 0, half - 0.5], [0, half, half - 0.5], [0, 0, 1]])
    inverse = np.linalg.solve(native_pixels, np.linalg.solve(native_to_chip, chip_pixels))
    return torch.from_numpy(inverse[:2].astype(np.float32))


def face_embedding(model, rgb, theta):
    """Return a unit embedding from RGB in [-1, 1], retaining input gradients."""
    with torch.autocast(device_type=rgb.device.type, enabled=False):
        theta = theta.to(device=rgb.device, dtype=torch.float32).unsqueeze(0)
        grid = F.affine_grid(theta, (1, 3, CHIP_SIZE, CHIP_SIZE), align_corners=False)
        # Sample in [0, 1] so the constant border is black after normalization.
        chip = F.grid_sample((rgb.float().clamp(-1, 1) + 1) * 0.5, grid, align_corners=False)
        return F.normalize(model(chip * 2 - 1), dim=-1)[0]
