from pathlib import Path
import sys

import torch

# Allow direct execution from outside the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate import encode_prompt, load_model

model, tokenizer, _ = load_model(device="cpu")
model.eval()
device = next(model.parameters()).device
ids = torch.tensor(
    [encode_prompt(tokenizer, "Once upon a time")],
    dtype=torch.long,
    device=device,
)
prefix_len = 4

with torch.inference_mode():
    _, cache = model(ids[:, :prefix_len], use_cache=True)

    for end in range(prefix_len + 1, ids.size(1) + 1):
        expected = model(ids[:, :end])[:, -1, :]
        actual, cache = model(
            ids[:, end - 1:end],
            past_key_values=cache,
            use_cache=True,
        )
        torch.testing.assert_close(
            actual[:, -1, :], expected, rtol=1e-4, atol=1e-5
        )
        print(f"上下文长度 {end}：logits 对齐")