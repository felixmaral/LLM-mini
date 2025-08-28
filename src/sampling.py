import torch
import argparse
from model import GPT, GPTConfig


def generate(model, idx, max_new_tokens, device):
    """Greedy generation from given context idx"""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size :]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]  # last token
        probs = torch.nn.functional.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = GPTConfig(
        vocab_size=256,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.block_size,
    )
    model = GPT(config).to(device)

    # load weights
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    # encode prompt as bytes
    prompt_ids = torch.tensor([list(args.prompt.encode("utf-8"))], dtype=torch.long).to(device)

    # generate
    out = generate(model, prompt_ids, args.max_new_tokens, device)[0].tolist()
    text = bytes(out).decode("utf-8", errors="ignore")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--prompt", type=str, default="the meaning of life is")
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=256)
    args = p.parse_args()

    main(args)