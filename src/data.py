import os
import math
import numpy as np
from typing import Tuple
import torch
from torch.utils.data import Dataset, DataLoader, random_split

# Byte-level tokenizer: map bytes [0..255] directly.
# We keep the data as uint8 and convert to torch.long when batching.

class ByteDataset(Dataset):
    def __init__(self, path: str, block_size: int):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Dataset file not found: {path}")
        with open(path, 'rb') as f:
            raw = f.read()
        self.data = np.frombuffer(raw, dtype=np.uint8)
        self.block_size = block_size

    def __len__(self):
        # Number of starting positions for input blocks
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.block_size]
        y = self.data[idx + 1: idx + 1 + self.block_size]
        return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))


def build_dataloaders(path: str, block_size: int, batch_size: int, train_split: float = 0.99):
    full = ByteDataset(path, block_size)
    n_train = int(len(full) * train_split)
    n_val = len(full) - n_train
    train_set, val_set = random_split(full, [n_train, n_val], generator=torch.Generator().manual_seed(1337))

    def collate(batch):
        xs, ys = zip(*batch)
        x = torch.stack(xs)
        y = torch.stack(ys)
        return x, y

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=True, num_workers=2, collate_fn=collate)
    return train_loader, val_loader, 256  # vocab size