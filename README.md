# LLMs From Scratch: A First Training Run

A minimal, readable GPT trained from scratch on Shakespeare. The goal is not
to build a useful model — it's to watch the whole pipeline work once, so the
vocabulary of the LLM ecosystem (tokens, loss, checkpoints, fine-tuning)
stops being abstract.

~10M parameters, trains on a single consumer GPU (or CPU, slowly), and starts
producing Shakespeare-flavored text within minutes.

## The one idea

An LLM does exactly one thing: given a sequence of tokens, predict the next
token.

Training is a loop:

```
sample a chunk of text  →  model predicts next token at every position
                        →  loss = how wrong it was (cross-entropy)
                        →  backprop: nudge every weight to be less wrong
                        →  repeat a few thousand times
```

Everything else — chat, code generation, "reasoning" — is that loop at scale,
plus alignment training (RLHF/instruction tuning) on top.

## Files

| File | What it is |
|---|---|
| `train_gpt.py` | Tokenizer, GPT model, training loop, text sampling. Read this top to bottom. |
| `sample.py` | Generate text from a saved checkpoint. |
| `test_causal.py` | Verifies the model can't see future tokens (the classic GPT bug). |
| `data/tinyshakespeare.txt` | ~1.1 MB of Shakespeare. Small enough to iterate fast. |
| `checkpoints/` | Saved model weights (created by training). |

## Setup

```bash
# Python 3.12 environment
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128

# Dataset (already included, but here's where it came from)
# https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Verify CUDA:

```bash
LD_LIBRARY_PATH=/run/opengl-driver/lib \
  .venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> **NixOS note:** the NVIDIA driver lives in `/run/opengl-driver/lib`, which
> torch doesn't search by default. Prefix every command with
> `LD_LIBRARY_PATH=/run/opengl-driver/lib` (or export it in your shell) or
> CUDA silently falls back to CPU.

## Train

Quick smoke test (a few minutes, loss drops from ~4.2 to ~2.5):

```bash
LD_LIBRARY_PATH=/run/opengl-driver/lib .venv/bin/python train_gpt.py --max_iters 300
```

Real run (~11 min on an RTX 5060, val loss ~1.47):

```bash
LD_LIBRARY_PATH=/run/opengl-driver/lib .venv/bin/python train_gpt.py
```

Training uses bf16 autocast (tensor-core matmuls, float32 elsewhere) for ~3x
throughput. Early samples are gibberish — that's the model before it has
learned anything; letters gradually become words around step 1000-2000.

## Sample

```bash
LD_LIBRARY_PATH=/run/opengl-driver/lib .venv/bin/python sample.py --prompt "ROMEO:" --tokens 500
```

## Sanity check: the causal mask

```bash
.venv/bin/python test_causal.py
```

The causal mask is the single easiest thing to get wrong in a GPT. If
attention can see *future* tokens, the model doesn't learn to predict —
it learns to copy the next token. Training and validation loss both
collapse to ~0 (it looks like a perfect model!) but generated text is
gibberish, because at sampling time there is no future token to copy.

This repo hit exactly that bug during development: the mask was a float
tensor, which `scaled_dot_product_attention` interprets as an *additive*
mask (+1 to past scores) instead of a boolean keep/block mask. One
`dtype=torch.bool` fixed it. `test_causal.py` locks the invariant:
changing future tokens must not change earlier logits.

## Reading the numbers

- **Vocab size** — the char-level tokenizer has ~65 tokens. GPT-4-class
  models use ~100k subword tokens. Same principle, different granularity.
- **Initial loss ≈ ln(vocab_size)** — ~4.2 here. That's what "predicting
  uniformly at random" scores. If your starting loss is far from this,
  something is wrong with init.
- **Train vs val loss** — val loss is measured on text the model never
  trained on. When train loss falls but val loss rises, the model is
  memorizing (overfitting). That gap is why datasets have held-out splits.
- **Temperature** — sampling sharpness. Low = repetitive and safe,
  high = creative and incoherent.
- **top_k** — only sample from the k most likely next tokens. Crude but
  effective; `top_p` (nucleus) is the common modern variant.

## Map of the ecosystem (where to go next)

| Concept here | What it looks like at scale |
|---|---|
| Char tokenizer | BPE tokenizers (`tiktoken`, HF `tokenizers`) |
| 10M params, 6 layers | 7B-400B+ params, 32-100+ layers, mixture-of-experts |
| `train_gpt.py` loop | Training frameworks: PyTorch FSDP, DeepSpeed, Megatron |
| Shakespeare corpus | Trillions of tokens, deduplicated and filtered |
| Random init | Pretrained checkpoints from the HF Hub |
| This checkpoint | LoRA/QLoRA fine-tuning with `transformers` + `peft` |
| `sample.py` | Inference servers: vLLM, llama.cpp, Ollama |

The natural next step: fine-tune a small pretrained model (e.g.
Qwen2.5-0.5B) with LoRA on your own data. The concepts transfer directly —
loss curves, checkpoints, train/val splits, overfitting — but you inherit
everything the pretrained model already knows.

## Credits

Architecture follows Andrej Karpathy's nanoGPT, condensed into one
beginner-readable file. Dataset is the classic tiny-shakespeare corpus from
his char-rnn repository.
