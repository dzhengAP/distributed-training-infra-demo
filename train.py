"""
train.py — distributed training entrypoint
-------------------------------------------
Run:
  torchrun --nproc_per_node=4 train.py          # 4 GPUs
  torchrun --nproc_per_node=4 train.py --cpu    # CPU / Gloo
"""

import os, argparse
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from config  import Config
from model   import GPT
from dataset import get_loader
from trainer import Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    rank       = int(os.environ.get("RANK",       0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    use_cpu = args.cpu or not torch.cuda.is_available()
    backend = "gloo" if use_cpu else "nccl"
    device  = torch.device("cpu" if use_cpu else f"cuda:{local_rank}")

    dist.init_process_group(backend=backend)
    if not use_cpu:
        torch.cuda.set_device(local_rank)

    cfg    = Config()
    loader = get_loader(cfg, rank, world_size, pin_memory=not use_cpu)

    model = GPT(cfg).to(device)
    model = DDP(model, device_ids=None if use_cpu else [local_rank])

    trainer = Trainer(model, loader, cfg, rank, world_size, device)
    trainer.train()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
