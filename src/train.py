import os
import torch
import argparse
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from tqdm import tqdm

from model import GPT, GPTConfig


# --- Dataset: byte-level sobre text8 ---
class ByteDataset(Dataset):
    def __init__(self, path, block_size=256):
        with open(path, "rb") as f:
            data = f.read()
        self.data = torch.tensor(list(data), dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + 1 + self.block_size]
        return x, y


def get_loaders(path, block_size=256, batch_size=32, split=0.99):
    dataset = ByteDataset(path, block_size)
    n = len(dataset)
    n_train = int(n * split)
    n_val = n - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=True)
    return train_loader, val_loader


# --- Training loop ---
def train(args):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = get_loaders(args.data, args.block_size, args.batch_size)

    config = GPTConfig(
        vocab_size=256,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.block_size,
    )
    model = GPT(config).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    optimizer = AdamW(model.parameters(), lr=args.lr)

    os.makedirs("checkpoints", exist_ok=True)
    save_every_iters = 5000  # guarda cada 5k iteraciones
    iteration = 0

    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            optimizer.step()

            iteration += 1
            pbar.set_postfix(loss=loss.item(), iteration=iteration)

            # Guardado de checkpoint cada 5000 iteraciones
            if iteration % save_every_iters == 0:
                save_path = f"checkpoints/checkpoint_iter{iteration}.pt"
                torch.save(model.state_dict(), save_path)
                print(f"Checkpoint saved at iteration {iteration}: {save_path}")

        # Eval al final de la época
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        print(f"Epoch {epoch+1} validation loss: {val_loss:.4f}")

        # Guardado de checkpoint al final de la época
        save_path = f"checkpoints/epoch{epoch+1}.pt"
        torch.save(model.state_dict(), save_path)
        print(f"Checkpoint saved at end of epoch {epoch+1}: {save_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="text8", help="path to text8 file")
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=256)
    args = p.parse_args()

    train(args)