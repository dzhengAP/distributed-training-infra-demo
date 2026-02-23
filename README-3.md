# ddp-demo

Minimal distributed training with PyTorch DDP. Karpathy-style — no magic, just the essentials.

## Structure

```
ddp-demo/
├── config.py    # hyperparameters (single source of truth)
├── model.py     # GPT, Block, CausalSelfAttention
├── dataset.py   # CharDataset + distributed data loader
├── trainer.py   # training loop
└── train.py     # entrypoint — wires everything together
```

## Quickstart

```bash
# 4 GPUs (NCCL)
torchrun --nproc_per_node=4 train.py

# CPU only — works on any machine (Gloo backend)
torchrun --nproc_per_node=4 train.py --cpu

# Single GPU / single process
torchrun --nproc_per_node=1 train.py
```

**Optional:** drop in `input.txt` (e.g. [tiny shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)) for real data. Without it, synthetic text is used automatically.

## Requirements

```bash
pip install torch
```

## How it works

Three things change compared to a standard single-GPU training script:

```python
dist.init_process_group(backend="nccl")       # 1. init the process group
model = DDP(model, device_ids=[local_rank])   # 2. wrap the model
sampler = DistributedSampler(dataset, ...)    # 3. shard the data
```

Everything else — the forward pass, `loss.backward()`, `optimizer.step()` — is identical. DDP intercepts `backward()` and all-reduces gradients across all ranks automatically.

`torchrun` launches one process per GPU and sets `RANK`, `LOCAL_RANK`, and `WORLD_SIZE` environment variables so each process knows its identity.

## Config

Edit `config.py` to change model size or training hyperparameters:

```python
@dataclass
class Config:
    vocab_size: int = 65     # updated automatically from data
    block_size: int = 64     # context length
    n_embd:     int = 128
    n_head:     int = 4
    n_layer:    int = 3
    batch_size: int = 32     # per-GPU
    max_iters:  int = 300
    lr:         float = 3e-4
```

The effective batch size is `batch_size × world_size`. With 4 GPUs that's 128.

## Model

A small GPT-2 style transformer (~30K params at default config). Weight tying between token embedding and output head. No dropout, no bias — keeps it readable.

## Expected output

```
GPT | 30.2K params | world=4 | device=cuda:0
step    0 | loss 4.1724 | 12.3K tok/s
step   50 | loss 3.2891 | 48.7K tok/s
step  100 | loss 2.9104 | 49.1K tok/s
...
```

Loss should drop from ~4.1 (random) toward ~2.5–3.0 within 300 steps on synthetic data, lower on real text.
