import torch

from generate import encode_prompt, main, sample_next_token, validate_sampling


@torch.inference_mode()
def generate_text_cached(model, tokenizer, prompt, max_new_tokens=200,
                         temperature=0.8, top_k=20, generator=None):
    """使用 KV Cache 续写；第一版只支持不发生窗口截断的情况。"""
    validate_sampling(max_new_tokens, temperature, top_k)
    prompt_ids = encode_prompt(tokenizer, prompt)
    device = next(model.parameters()).device
    model.eval()

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prefix_length = ids.size(1)
    if max_new_tokens > 0 and prefix_length + max_new_tokens - 1 > model.block_size:
        raise ValueError("本次生成会发生窗口截断，请缩短前缀或减少生成字符数")

    past_key_values = None
    for _ in range(max_new_tokens):
        context = ids if past_key_values is None else ids[:, -1:]
        logits, past_key_values = model(
            context, past_key_values=past_key_values, use_cache=True
        )
        next_id = sample_next_token(logits[:, -1, :], temperature, top_k, generator)
        ids = torch.cat((ids, next_id), dim=1)

    return tokenizer.decode(ids[0, prefix_length:].tolist())


if __name__ == "__main__":
    main(generate_fn=generate_text_cached)