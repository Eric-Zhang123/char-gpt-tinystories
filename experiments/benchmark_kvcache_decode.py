"""固定 32 个 decode 位置，扫描不同前缀长度的 CUDA 前向耗时。"""

import csv
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
# Allow direct execution from outside the project root.
sys.path.insert(0, str(PROJECT_DIR))

from generate import encode_prompt, load_model


DECODE_STEPS = 32
REPEATS = 20
WARMUP_ROUNDS = 2
LENGTHS = [*range(50, 451, 50)]
prefix_lengths = [LENGTHS[offset:] + LENGTHS[:offset] for offset in (0, 3, 6)]
RESULTS_DIR = PROJECT_DIR / "benchmark_results" / "kvcache_decode"


@torch.inference_mode()
def main():
    # 沿用 generate.py 的精度设置。
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer, _ = load_model(device="cuda")
    device = next(model.parameters()).device

    text = "Once upon a time" * 32
    ids = torch.tensor(
        [encode_prompt(tokenizer, text)], dtype=torch.long, device=device
    )
    if max(LENGTHS) + DECODE_STEPS > min(ids.size(1), model.block_size):
        raise ValueError("最长前缀加 decode 步数超出固定文本或模型窗口")

    def decode_no_cache(inputs):
        for x in inputs:
            model(x)

    def decode_cached(inputs, cache):
        for x in inputs:
            _, cache = model(x, past_key_values=cache, use_cache=True)

    def mean_ms(decode, inputs, *args):
        torch.cuda.synchronize(device)
        start = perf_counter()
        for _ in range(REPEATS):
            decode(inputs, *args)
        torch.cuda.synchronize(device)
        return (perf_counter() - start) * 1000 / (REPEATS * len(inputs))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = RESULTS_DIR / f"decode_scan_{timestamp}.csv"
    fields = (
        "round", "position", "prefix_len", "decode_steps", "repeats", "warmup_rounds",
        "order", "no_cache_ms_per_step", "cached_ms_per_step",
    )
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for round_no, lengths in enumerate(prefix_lengths, start=1):
            for position, prefix_len in enumerate(lengths, start=1):
                ends = range(prefix_len + 1, prefix_len + DECODE_STEPS + 1)
                full_inputs = [ids[:, :end] for end in ends]
                single_inputs = [ids[:, end - 1:end] for end in ends]
                _, prefix_cache = model(ids[:, :prefix_len], use_cache=True)
                for _ in range(WARMUP_ROUNDS):
                    decode_no_cache(full_inputs)
                    decode_cached(single_inputs, prefix_cache)

                # 每次访问都测两种顺序，并轮换哪一种先测。
                orders = ("no_cache_first", "cached_first")
                if (round_no + position) % 2:
                    orders = orders[::-1]
                rows = []
                for order in orders:
                    if order == "no_cache_first":
                        no_cache_ms = mean_ms(decode_no_cache, full_inputs)
                        cached_ms = mean_ms(decode_cached, single_inputs, prefix_cache)
                    else:
                        cached_ms = mean_ms(decode_cached, single_inputs, prefix_cache)
                        no_cache_ms = mean_ms(decode_no_cache, full_inputs)
                    rows.append((round_no, position, prefix_len, DECODE_STEPS, REPEATS,
                                 WARMUP_ROUNDS, order, no_cache_ms, cached_ms))

                writer.writerows(rows)
                stream.flush()
                for *_, order, no_cache_ms, cached_ms in rows:
                    label = "无→有" if order == "no_cache_first" else "有→无"
                    print(f"第 {round_no} 轮 | 前缀 {prefix_len:3d} | [{label}] "
                          f"无缓存 {no_cache_ms:.3f}，有缓存 {cached_ms:.3f} ms/步",
                          flush=True)
    print(f"原始结果：{output}")


if __name__ == "__main__":
    main()
