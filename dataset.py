import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from config import Config


class CharDataset(Dataset):
    def __init__(self, text: str, cfg: Config):
        chars = sorted(set(text))
        self.block_size = cfg.block_size
        stoi = {c: i for i, c in enumerate(chars)}
        self.data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        # update vocab_size in-place so model knows the real value
        cfg.vocab_size = len(chars)

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, i):
        x = self.data[i     : i + self.block_size]
        y = self.data[i + 1 : i + self.block_size + 1]
        return x, y


def get_loader(cfg: Config, rank: int, world_size: int, pin_memory: bool) -> DataLoader:
    import os
    text = open("input.txt").read() if os.path.exists("input.txt") else "hello world! " * 5000
    dataset = CharDataset(text, cfg)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    return DataLoader(
        dataset,
        batch_size = cfg.batch_size,
        sampler    = sampler,
        pin_memory = pin_memory,
        num_workers = 0,
    )
