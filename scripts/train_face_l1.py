"""Train the Klein try-on LoRA with decoded face L1 and optional ArcFace loss."""

import csv
import hashlib
import io
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint

from musubi_tuner.dataset.bucket import BucketBatchManager
from musubi_tuner.flux_2 import flux2_utils
from musubi_tuner.flux_2.flux2_models import AttnBlock, ResnetBlock, Upsample
from musubi_tuner.flux_2_train_network import flux2_setup_parser
from musubi_tuner.hv_train_network import read_config_from_file, setup_parser_common
from musubi_tuner.training.timesteps import get_sigmas
from musubi_tuner.training.trainer_base import DIRECT_TIMESTEP_SAMPLING_METHODS

from train_with_previews import PreviewTrainer, add_preview_arguments, configure_previews
from face_arcface import ALIGNMENT, EMBEDDING_SIZE, face_embedding, file_sha256, load_arcface

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceTarget:
    box: tuple[int, int, int, int]
    size: tuple[int, int]
    pixels: torch.Tensor


def read_face_target(path: Path, record: dict) -> FaceTarget | None:
    if Path(record["image_path"]).resolve() != path:
        raise ValueError(f"{path.stem}: face-crop record points at a different target image.")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError(f"{path.stem}: target image changed. Rebuild the face-crop file.")
    if record["box"] is None:
        return None

    left, top, right, bottom = record["box"]
    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
        if list(image.size) != record["size"] or not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"{path.stem}: invalid face crop for the prepared target.")
        pixels = np.array(image.convert("RGB").crop((left, top, right, bottom)), dtype=np.float32)
    rgb = torch.from_numpy(pixels).permute(2, 0, 1).div_(127.5).sub_(1.0)
    return FaceTarget((left, top, right, bottom), (width, height), rgb)


class FaceCropBatchManager(BucketBatchManager):
    def __getitem__(self, index):
        batch = super().__getitem__(index)
        bucket_reso, batch_index = self.bucket_batch_indices[index]
        start = batch_index * self.batch_size
        items = self.buckets[bucket_reso][start : start + self.batch_size]
        batch["face_case_ids"] = [item.item_key for item in items]
        return batch


def checkpointed_forward(forward):
    def run(x):
        return checkpoint(forward, x, use_reentrant=False, preserve_rng_state=False)

    return run


class FaceL1Trainer(PreviewTrainer):
    def __init__(self):
        super().__init__()
        self.face_targets: dict[str, FaceTarget | None] = {}
        self.face_vae = None
        self.first_face_loss = True
        self.arcface = None
        self.identity_targets = {}
        self.batch_losses = None

    def _build_dataset(self, args):
        group, collator, epoch = super()._build_dataset(args)
        records = json.loads(args.face_crops.read_text(encoding="utf-8-sig"))["cases"]
        targets = {}
        for dataset in group.datasets:
            manager = dataset.batch_manager
            manifest_name = getattr(dataset.datasource, "image_jsonl_file", None)
            if not manifest_name or manager.batch_size != 1:
                raise ValueError("Face L1 uses a prepared image JSONL dataset with batch size 1.")
            if getattr(dataset.datasource, "multiple_target", False):
                raise ValueError("Face L1 uses one ground-truth image per training example.")

            manifest = Path(manifest_name)
            for line in manifest.read_text(encoding="utf-8-sig").splitlines():
                target = (manifest.parent / json.loads(line)["image_path"]).resolve(strict=True)
                if target.stem in targets:
                    raise ValueError(f"Duplicate face target case ID: {target.stem}")
                targets[target.stem] = target
            dataset.batch_manager = FaceCropBatchManager(
                manager.buckets, manager.batch_size, manager.num_timestep_buckets,
            )

        if targets.keys() != records.keys():
            raise ValueError("Face-crop case IDs must match the training JSONL. Rebuild the face-crop file for this split.")
        cached_ids = {
            item.item_key for dataset in group.datasets for bucket in dataset.batch_manager.buckets.values() for item in bucket
        }
        if cached_ids != targets.keys():
            raise ValueError("Training cache case IDs differ from the face-crop targets.")
        self.face_targets = {case_id: read_face_target(path, records[case_id]) for case_id, path in targets.items()}
        found = sum(target is not None for target in self.face_targets.values())
        if found == 0 and args.face_loss_weight > 0:
            raise ValueError("The training split has no detected faces for the face loss.")
        logger.info("Loaded %d/%d face crops. Face L1 weight %.4f, maximum noise %.2f.",
                    found, len(targets), args.face_loss_weight, args.face_max_noise)
        if args.arcface_weights is not None:
            self.load_identity_targets(args)
        return group, collator, epoch

    def load_identity_targets(self, args):
        expected = {
            "alignment": ALIGNMENT,
            "weights_sha256": file_sha256(args.arcface_weights),
            "face_crops_sha256": file_sha256(args.face_crops),
        }
        with safe_open(args.arcface_targets, framework="pt", device="cpu") as cache:
            if cache.metadata() != expected:
                raise ValueError("ArcFace target cache does not match the model and face crops. Rebuild it.")
            keys = set(cache.keys())
            for case_id in sorted({key.rsplit(".", 1)[0] for key in keys}):
                theta_key, embedding_key = f"{case_id}.theta", f"{case_id}.embedding"
                if self.face_targets.get(case_id) is None or not {theta_key, embedding_key} <= keys:
                    raise ValueError(f"{case_id}: ArcFace cache does not match the training split.")
                theta, embedding = cache.get_tensor(theta_key), cache.get_tensor(embedding_key)
                if (theta.shape != (2, 3) or embedding.shape != (EMBEDDING_SIZE,)
                        or not torch.isfinite(theta).all() or not torch.isfinite(embedding).all()
                        or abs(embedding.norm().item() - 1) > 1e-4):
                    raise ValueError(f"{case_id}: invalid ArcFace alignment or embedding.")
                self.identity_targets[case_id] = theta, embedding
                keys.difference_update((theta_key, embedding_key))
            if keys or not self.identity_targets:
                raise ValueError("ArcFace cache must contain usable training target embeddings.")
        self.arcface = load_arcface(args.arcface_weights)
        logger.info("Loaded %d/%d ArcFace targets. ArcFace weight %.4f.",
                    len(self.identity_targets), len(self.face_targets), args.arcface_weight)

    def call_dit(self, args, accelerator, transformer, latents, batch, noise, noisy_model_input,
                 timesteps, network_dtype, **kwargs):
        output = super().call_dit(args, accelerator, transformer, latents, batch, noise, noisy_model_input,
                                  timesteps, network_dtype, **kwargs)
        output.extra["noisy_latent"] = noisy_model_input
        output.extra["case_id"] = batch["face_case_ids"][0]
        return output

    def compute_loss(self, args, output, timesteps, noise_scheduler, dit_dtype, network_dtype, global_step):
        flow, metrics = super().compute_loss(args, output, timesteps, noise_scheduler, dit_dtype, network_dtype, global_step)
        case_id = output.extra["case_id"]
        face = self.face_targets[case_id]
        identity = self.identity_targets.get(case_id)
        if face is None or (args.face_loss_weight == 0 and identity is None):
            return flow, metrics | {"loss/face_l1_active": 0}

        # Direct sampling stores timesteps as 1000 * noise fraction + 1 in Musubi.
        if args.timestep_sampling in DIRECT_TIMESTEP_SAMPLING_METHODS:
            noise_fraction = (timesteps.item() - 1.0) / 1000.0
        else:
            noise_fraction = get_sigmas(noise_scheduler, timesteps, timesteps.device, n_dim=1, dtype=torch.float32).item()
        metrics |= {"loss/face_noise": noise_fraction}
        if noise_fraction > args.face_max_noise:
            return flow, metrics | {"loss/face_l1_active": 0, "loss/face_flow": flow.detach().item()}

        if self.face_vae is None:
            vae = flux2_utils.load_ae(args.vae, torch.bfloat16, "cpu", disable_mmap=True)
            del vae.encoder
            self.face_vae = vae.eval().requires_grad_(False).to(output.pred.device)
            for block in self.face_vae.decoder.modules():
                if isinstance(block, (ResnetBlock, AttnBlock, Upsample)):
                    block.forward = checkpointed_forward(block.forward)

        noisy = output.extra["noisy_latent"].float()
        predicted_clean = (noisy - noise_fraction * output.pred.float()).to(torch.bfloat16)
        decoded = self.face_vae.decode(predicted_clean)
        if decoded.shape[-2:] != (face.size[1], face.size[0]):
            raise ValueError(f"{case_id}: decoded size differs from the prepared target.")
        left, top, right, bottom = face.box
        prediction = decoded[0, :, top:bottom, left:right].float()
        face_l1 = F.l1_loss(prediction, face.pixels.to(prediction.device))
        value = face_l1.detach().item()
        if self.first_face_loss:
            logger.info("First face L1 at update %d, case %s, noise %.3f, crop %s, loss %.6f.",
                        global_step + 1, case_id, noise_fraction, face.box, value)
            self.first_face_loss = False
        total = flow + args.face_loss_weight * face_l1
        metrics |= {
            "loss/face_l1_active": int(args.face_loss_weight > 0),
            "loss/face_l1": value,
            "loss/face_flow": flow.detach().item(),
        }
        if identity is not None:
            theta, target_embedding = identity
            if self.arcface.conv1.weight.device != decoded.device:
                self.arcface.to(decoded.device)
            predicted_embedding = face_embedding(self.arcface, decoded, theta)
            cosine = torch.dot(predicted_embedding, target_embedding.to(decoded.device)).clamp(-1, 1)
            identity_loss = 1 - cosine
            total = total + args.arcface_weight * identity_loss
            metrics |= {"loss/arcface_active": 1, "loss/arcface": identity_loss.detach().item()}
        return total, metrics

    def process_batch(self, args, accelerator, transformer, network, batch, *rest, **kwargs):
        loss, metrics = super().process_batch(args, accelerator, transformer, network, batch, *rest, **kwargs)
        if self.arcface is not None:
            total = loss.detach().item()
            self.batch_losses = {
                "case_id": batch["face_case_ids"][0],
                "noise_fraction": metrics.get("loss/face_noise", ""),
                "flow_mse": metrics.get("loss/face_flow", total),
                "face_l1_active": metrics["loss/face_l1_active"],
                "face_l1": metrics.get("loss/face_l1", ""),
                "weighted_face_l1": args.face_loss_weight * metrics.get("loss/face_l1", 0.0),
                "arcface_active": metrics.get("loss/arcface_active", 0),
                "arcface": metrics.get("loss/arcface", ""),
                "weighted_arcface": args.arcface_weight * metrics.get("loss/arcface", 0.0),
                "total_loss": total,
            }
        return loss, metrics

    def on_post_optimizer_step(self, args, accelerator, network, transformer, sync_gradients, global_step):
        super().on_post_optimizer_step(args, accelerator, network, transformer, sync_gradients, global_step)
        if self.batch_losses is None or not sync_gradients or not accelerator.is_main_process:
            return
        row = {"local_step": global_step + 1} | self.batch_losses
        path = Path(args.output_dir) / "face-loss.csv"
        with path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)


def face_l1_parser():
    parser = flux2_setup_parser(setup_parser_common())
    add_preview_arguments(parser, required=False)
    parser.add_argument("--face_crops", required=True, type=Path)
    parser.add_argument("--face_loss_weight", type=float, default=0.05)
    parser.add_argument("--face_max_noise", type=float, default=0.5)
    parser.add_argument("--arcface_weights", type=Path)
    parser.add_argument("--arcface_targets", type=Path)
    parser.add_argument("--arcface_weight", type=float, default=0.01)
    return parser


def main() -> None:
    parser = face_l1_parser()
    args = read_config_from_file(parser.parse_args(), parser)
    if not math.isfinite(args.face_loss_weight) or args.face_loss_weight < 0:
        parser.error("--face_loss_weight must be finite and at least zero.")
    if not 0 <= args.face_max_noise <= 1:
        parser.error("--face_max_noise must be between zero and one.")
    if bool(args.arcface_weights) != bool(args.arcface_targets):
        parser.error("--arcface_weights and --arcface_targets must be provided together.")
    if args.arcface_weights and (not math.isfinite(args.arcface_weight) or args.arcface_weight <= 0):
        parser.error("--arcface_weight must be finite and positive when ArcFace is enabled.")
    configure_previews(args, parser)
    FaceL1Trainer().train(args)


if __name__ == "__main__":
    main()
