"""第二轮实验：GPU 预检、30,000 步训练、重载验证和全部固定续写比较。"""
import contextlib
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import torch
from torch.utils.data import DataLoader, Subset

# Allow direct execution of this script from outside the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import load_text, prepare_datasets, file_sha256
from generate import load_model, generate_text
from train import PROJECT_DIR, parse_args, run_training, evaluate

PROMPTS = [
    "Once upon a time, there was a little girl named Lily.",
    "One day, a little dog found a red ball.",
    "Tom wanted to help his friend, but he could not find the key.",
]
OLD_CHECKPOINT = PROJECT_DIR / "training_runs" / "tinystories_l4_d256_h4_10k_20261120_175558_988637" / "best.pt"


def checkpoint_checks(output, batch_size):
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    steps = config["training_config"]["max_steps"]
    assert last["step"] == last["scheduler"]["last_epoch"] == steps
    assert math.isclose(last["optimizer"]["param_groups"][0]["lr"], 1e-5, abs_tol=1e-12)
    assert file_sha256(config["data_path"]) == config["data_info"]["data_sha256"]
    assert file_sha256(config["val_data_path"]) == config["data_info"]["val_data_sha256"]
    model, tokenizer, info = load_model(output / "best.pt", "cuda")
    tok, train, val = prepare_datasets(load_text(config["data_path"]),
                                      load_text(config["val_data_path"]),
                                      config["model_config"]["block_size"])
    assert tok.chars == tokenizer.chars
    del train
    loader = DataLoader(Subset(val, best["validation_indices"]), batch_size=batch_size,
                        shuffle=False)
    actual = evaluate(model, loader, "cuda")
    assert math.isclose(actual, best["val_loss"], rel_tol=0, abs_tol=1e-6)
    with (output / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("train_loss", "val_loss", "grad_norm", "learning_rate"):
            if row[key]:
                assert math.isfinite(float(row[key]))
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model, tokenizer, dict(best_step=best["step"], best_val_loss=best["val_loss"],
                                  reproduced_val_loss=actual, last_val_loss=last["val_loss"],
                                  last_step=last["step"], elapsed_seconds=float(rows[-1]["elapsed_seconds"]),
                                  train_seconds=float(rows[-1]["train_seconds"]))


def preflight():
    attempts = []
    for batch_size in (16, 8, 4):
        try:
            torch.cuda.reset_peak_memory_stats()
            with tempfile.TemporaryDirectory(prefix="tinystories_round2_check_") as temporary:
                args = parse_args(["--device", "cuda", "--max-steps", "2", "--batch-size", str(batch_size),
                                   "--eval-interval", "1", "--eval-batches", str(640 // batch_size),
                                   "--output-dir", str(Path(temporary) / "run")])
                output = run_training(args)
                model, tok, result = checkpoint_checks(output, batch_size)
                changed = torch.randint(tok.vocab_size, (1, 512), device="cuda")
                original = changed.clone()
                changed[:, 256:] = (changed[:, 256:] + 1) % tok.vocab_size
                model.eval()
                with torch.inference_mode():
                    torch.testing.assert_close(model(original)[:, :256], model(changed)[:, :256],
                                               rtol=0, atol=0)
                sample = generate_text(model, tok, PROMPTS[0], 8, 0.7, 20,
                                       torch.Generator(device="cuda").manual_seed(42))
                assert len(sample) == 8
                attempts.append(dict(batch_size=batch_size, passed=True,
                                     max_allocated_bytes=torch.cuda.max_memory_allocated(),
                                     max_reserved_bytes=torch.cuda.max_memory_reserved()))
                del model, tok
            torch.cuda.empty_cache()
            return batch_size, attempts
        except torch.cuda.OutOfMemoryError:
            attempts.append(dict(batch_size=batch_size, passed=False, reason="CUDA out of memory"))
            torch.cuda.empty_cache()
            print(f"batch size {batch_size} 显存不足，尝试下一档。", flush=True)
    raise RuntimeError(f"batch size 16、8、4 均未通过显存检查：{attempts}")


def compare(output):
    samples = []
    for label, checkpoint in (("old", OLD_CHECKPOINT), ("new", output / "best.pt")):
        model, tok, info = load_model(checkpoint, "cuda")
        for prompt in PROMPTS:
            for seed in (42, 123):
                for length in (150, 500):
                    text = generate_text(model, tok, prompt, length, 0.7, 20,
                                         torch.Generator(device="cuda").manual_seed(seed))
                    assert len(text) == length
                    samples.append(dict(model=label, checkpoint=str(checkpoint),
                                        context=model.block_size, prompt=prompt, seed=seed,
                                        max_new_tokens=length, temperature=0.7, top_k=20, continuation=text))
        del model, tok
        torch.cuda.empty_cache()
    (output / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    parts = ["# 全部固定续写对比", "原样输出，不筛选样例。旧模型上下文 256，新模型 512。"]
    for item in samples:
        parts.extend([f"## {item['model']} / seed {item['seed']} / {item['max_new_tokens']} 字符",
                      f"输入：{item['prompt']}", "```text", item['continuation'], "```"])
    (output / "samples.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return len(samples)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("本实验要求可用 CUDA")
    started = time.perf_counter()
    batch_size, attempts = preflight()
    print("GPU_PREFLIGHT", json.dumps(attempts), flush=True)
    args = parse_args(["--device", "cuda", "--batch-size", str(batch_size),
                       "--eval-batches", str(640 // batch_size)])
    assert args.max_steps == 30000
    torch.cuda.reset_peak_memory_stats()
    output = run_training(args)
    peak = dict(max_allocated_bytes=torch.cuda.max_memory_allocated(),
                max_reserved_bytes=torch.cuda.max_memory_reserved())
    model, tok, result = checkpoint_checks(output, batch_size)
    del model, tok
    torch.cuda.empty_cache()
    count = compare(output)
    result.update(batch_size=batch_size, preflight=attempts, training_memory=peak,
                  sample_count=count, gpu=torch.cuda.get_device_name(),
                  gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                  workflow_seconds=time.perf_counter() - started)
    (output / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ROUND_TWO_COMPLETE", str(output), json.dumps(result, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
