"""
Train a tiny GPT from scratch on Shakespeare.

This is a minimal, readable version of a decoder-only Transformer (GPT-style
language model). Everything is in one file so you can read it top to bottom:

  1. Data      -- load text, build a character-level tokenizer
  2. Model     -- embeddings + self-attention + MLP blocks (a real GPT)
  3. Training  -- the loop: forward pass, loss, backward pass, optimizer step
  4. Sampling  -- generate text from the trained model

Run:  .venv/bin/python train_gpt.py
Or:   .venv/bin/python train_gpt.py --max_iters 300   (quick smoke test)
"""

import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Data: character-level tokenization
# ---------------------------------------------------------------------------
# An LLM doesn't see text, it sees integers ("tokens"). The simplest
# tokenizer maps every character to an id. Real models use subword
# tokenizers (BPE) with ~100k tokens; the idea is identical.

def load_data(path="data/tinyshakespeare.txt"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Build the vocabulary: sorted set of all characters in the corpus.
    chars = sorted(set(text))
    vocab_size = len(chars)

    # Encoder: string -> list[int], Decoder: list[int] -> string
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    def encode(s):
        return [stoi[c] for c in s]

    def decode(ids):
        return "".join(itos[i] for i in ids)

    data = torch.tensor(encode(text), dtype=torch.long)

    # Split: 90% train, 10% validation. The validation split is text the
    # model never trains on, so it measures real generalization, not memory.
    n = int(0.9 * len(data))
    return data[:n], data[n:], vocab_size, encode, decode, stoi, itos


def get_batch(data, block_size, batch_size, device):
    """Sample `batch_size` random windows of `block_size` tokens.

    Input  x: tokens t .. t+block_size-1
    Target y: tokens t+1 .. t+block_size     (input shifted right by one)

    The model learns to predict the next token at every position.
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# 2. Model: a tiny GPT
# ---------------------------------------------------------------------------
# A GPT is a stack of identical "blocks". Each block does:
#   x = x + attention(norm(x))   # tokens look at earlier tokens
#   x = x + mlp(norm(x))         # each token thinks on its own
# Attention is the key idea: every token produces a query, key and value,
# and attends to previous tokens based on query-key similarity. The causal
# mask ensures a token can only see the past, never the future (that would
# be cheating when the task is "predict the next token").

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.n_embd = n_embd

        # One linear layer produces Q, K and V for all heads at once.
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask: True = may attend, False = blocked (future tokens).
        # NOTE: dtype must be bool. A float mask is *additive* in SDPA
        # (+1 to past scores, 0 elsewhere), which barely changes attention
        # and lets the model see the future -- it then "cheats" by copying
        # the next token, loss collapses to ~0 and generation is gibberish.
        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(block_size, block_size, dtype=torch.bool)
            ).view(1, 1, block_size, block_size),
            persistent=False,
        )

    def forward(self, x):
        B, T, C = x.shape  # batch, time (tokens), channels

        # (B, T, C) -> (B, T, 3C) -> 3 tensors of (B, n_head, T, head_dim)
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        # Attention scores: how much does token i care about token j?
        # PyTorch's scaled_dot_product_attention handles softmax and masking.
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=self.mask[:, :, :T, :T],
            dropout_p=self.attn_dropout.p if self.training else 0.0,
        )

        # Merge heads back: (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    """The per-token feed-forward network inside each block."""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: attention then MLP, each wrapped in a residual."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # communication between tokens
        x = x + self.mlp(self.ln2(x))   # computation within each token
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, dropout):
        super().__init__()
        self.block_size = block_size

        # Token embedding: id -> learned vector.
        # Position embedding: position -> learned vector (order matters).
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)

        # Language-model head: vector -> score for every token in the vocab.
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # Weight tying: input embedding and output head share weights.
        self.token_embedding.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size, f"sequence too long: {T} > {self.block_size}"

        pos = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(pos)
        x = self.dropout(x)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy: -log(probability the model gave the true next
            # token), averaged over every position in the batch.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressive sampling: predict one token, append, repeat."""
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens.
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # last position only

            if top_k is not None:
                topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < topk_vals[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


# ---------------------------------------------------------------------------
# 3. Training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iters", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--n_layer", type=int, default=6)
    parser.add_argument("--n_head", type=int, default=6)
    parser.add_argument("--n_embd", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval_interval", type=int, default=250)
    parser.add_argument("--out", type=str, default="checkpoints/gpt_shakespeare.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bf16 autocast: run the matrix multiplies in bfloat16 (fast tensor
    # cores), keep the rest in float32. ~2x faster on modern GPUs.
    use_amp = device == "cuda"
    torch.manual_seed(1337)
    print(f"device: {device}")

    train_data, val_data, vocab_size, encode, decode, stoi, itos = load_data()
    print(f"vocab size: {vocab_size} | train tokens: {len(train_data):,} "
          f"| val tokens: {len(val_data):,}")

    model = GPT(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,} (~{n_params / 1e6:.1f}M)")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95)
    )

    @torch.no_grad()
    def estimate_loss(eval_iters=50):
        """Average loss over several batches for a stable number."""
        model.eval()
        out = {}
        for name, data in [("train", train_data), ("val", val_data)]:
            losses = torch.zeros(eval_iters)
            for i in range(eval_iters):
                x, y = get_batch(data, args.block_size, args.batch_size, device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    _, loss = model(x, y)
                losses[i] = loss.item()
            out[name] = losses.mean().item()
        model.train()
        return out

    # A good random init gives loss ~ ln(vocab_size). If your first loss is
    # around 4.2 (ln 65), the model is starting from pure noise -- correct.
    print(f"initial loss (random init): {estimate_loss(10)['val']:.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    best_val = float("inf")
    t0 = time.time()

    for step in range(args.max_iters + 1):
        if step % args.eval_interval == 0 and step > 0:
            losses = estimate_loss()
            dt = time.time() - t0
            print(f"step {step:5d} | train {losses['train']:.3f} "
                  f"| val {losses['val']:.3f} | {dt:.0f}s")

            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": vars(args) | {"vocab_size": vocab_size},
                        "stoi": stoi,
                        "itos": itos,
                    },
                    args.out,
                )
                print(f"  saved checkpoint ({args.out})")

        x, y = get_batch(train_data, args.block_size, args.batch_size, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Gradient clipping: keeps occasional huge gradients from blowing
        # up the weights.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0:
            print(f"step {step:5d} | loss {loss.item():.3f}")

    # Final sample so you can eyeball what it learned.
    print("\n--- sample ---")
    start = torch.tensor([encode("\n")], dtype=torch.long, device=device)
    out = model.generate(start, max_new_tokens=300, temperature=0.8, top_k=40)
    print(decode(out[0].tolist()))
    print("--- end ---")
    print(f"\nbest val loss: {best_val:.3f}")


if __name__ == "__main__":
    main()
