"""
Sanity check: the causal mask must block future tokens.

If attention can see the future, the model "cheats" during training --
it copies the next token instead of predicting it. Loss collapses to ~0,
validation loss looks perfect, and generated text is gibberish because
at sampling time there is no future to copy.

The invariant: changing tokens at positions >= t must not change the
logits at position t.

Run:  .venv/bin/python test_causal.py
"""

import torch

from train_gpt import GPT


def main():
    torch.manual_seed(0)
    model = GPT(vocab_size=65, block_size=64, n_layer=2, n_head=2,
                n_embd=64, dropout=0.0).eval()

    T = 16
    x = torch.randint(0, 65, (1, T))

    with torch.no_grad():
        logits_a, _ = model(x)

        # Change every token after position 0. Position 0's logits must
        # be identical -- it is only allowed to look at itself.
        x2 = x.clone()
        x2[0, 1:] = torch.randint(0, 65, (T - 1,))
        logits_b, _ = model(x2)

        pos0_same = torch.allclose(logits_a[0, 0], logits_b[0, 0], atol=1e-5)
        assert pos0_same, (
            "CAUSAL MASK BROKEN: position 0's logits changed when future "
            "tokens changed. Check the mask dtype (must be bool)."
        )

        # Same check for a middle position: change only tokens after t=7.
        x3 = x.clone()
        x3[0, 8:] = torch.randint(0, 65, (T - 8,))
        logits_c, _ = model(x3)
        for t in range(8):
            assert torch.allclose(logits_a[0, t], logits_c[0, t], atol=1e-5), (
                f"CAUSAL MASK BROKEN: logits at position {t} depend on future tokens"
            )

    print("causal mask OK: past predictions are independent of future tokens")


if __name__ == "__main__":
    main()
