import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from config import Config


class Trainer:
    def __init__(self, model, loader: DataLoader, cfg: Config,
                 rank: int, world_size: int, device: torch.device):
        self.cfg        = cfg
        self.rank       = rank
        self.world_size = world_size
        self.device     = device
        self.loader     = loader
        self.model      = model
        self.optimizer  = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    def train(self):
        cfg   = self.cfg
        model = self.model

        if self.rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"GPT | {n_params/1e3:.1f}K params | "
                  f"world={self.world_size} | device={self.device}")

        t0        = time.time()
        data_iter = iter(self.loader)

        for step in range(cfg.max_iters):
            # ── fetch batch (reshuffle on epoch boundary) ──
            try:
                x, y = next(data_iter)
            except StopIteration:
                self.loader.sampler.set_epoch(step)
                data_iter = iter(self.loader)
                x, y = next(data_iter)

            x, y = x.to(self.device), y.to(self.device)

            # ── forward / backward / step ──
            _, loss = model(x, y)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()          # DDP all-reduces grads here
            self.optimizer.step()

            # ── logging (rank 0 only) ──
            if self.rank == 0 and step % 50 == 0:
                tok_s = (step + 1) * cfg.batch_size * cfg.block_size * self.world_size \
                        / (time.time() - t0)
                print(f"step {step:4d} | loss {loss.item():.4f} | {tok_s/1e3:.1f}K tok/s")
