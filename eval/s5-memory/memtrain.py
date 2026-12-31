"""S5: the face-loss trainer, logging peak GPU memory and seconds for each optimizer step."""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import torch
import train_face_l1 as T

Base = T.FaceL1Trainer


class MemoryTrainer(Base):
    last = None

    def on_post_optimizer_step(self, args, accelerator, network, transformer, sync_gradients, global_step):
        super().on_post_optimizer_step(args, accelerator, network, transformer, sync_gradients, global_step)
        now = time.perf_counter()
        row = {"step": global_step + 1, "seconds": "" if self.last is None else round(now - self.last, 2),
               "allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3)}
        self.last = now
        torch.cuda.reset_peak_memory_stats()
        path = Path(args.output_dir) / "memory.csv"
        with path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)


T.FaceL1Trainer = MemoryTrainer
T.main()
