from dataclasses import dataclass

@dataclass
class Config:
    # Model
    vocab_size: int = 65
    block_size: int = 64
    n_embd:     int = 128
    n_head:     int = 4
    n_layer:    int = 3

    # Training
    batch_size: int   = 32      # per-GPU
    max_iters:  int   = 300
    lr:         float = 3e-4
