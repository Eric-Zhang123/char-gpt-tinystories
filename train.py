"""字符级 GPT 训练入口：余弦学习率衰减、FP32、真实训练与独立验证。

先阅读 train_step() 和 evaluate()，再阅读 run_training() 中的调度。
默认 30000 步，无 warmup；学习时先用 --max-steps 100 --eval-interval 25 --eval-batches 5。
"""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler, Subset

from dataset import (TRAIN_PATH, STORY_SEPARATOR, load_text, prepare_datasets,
                     resolve_data_path, ensure_default_validation, file_sha256)
from model import GPT


PROJECT_DIR = Path(__file__).resolve().parent
METRIC_FIELDS = ("step", "train_loss", "train_window_steps", "val_loss",
                 "learning_rate", "grad_norm", "elapsed_seconds", "train_seconds")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=TRAIN_PATH)
    parser.add_argument("--val-data-path", type=Path, default=None,
                        help="独立验证故事文件；省略时使用/下载默认约 1MB 子集")
    parser.add_argument("--max-steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5,
                        help="余弦衰减的最低学习率，范围为 0 到初始学习率")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    # 保留小模型选项，便于在 CPU 做单步检查；正式默认是 6 层/6 头/384 维。
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    args = parser.parse_args(argv)
    for name in ("max_steps", "batch_size", "sequence_length", "eval_interval",
                 "eval_batches", "log_interval", "n_layer", "n_embd", "num_heads"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} 必须为正整数")
    for name in ("learning_rate", "grad_clip"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} 必须为有限正数")
    if (not math.isfinite(args.min_learning_rate)
            or not 0 <= args.min_learning_rate <= args.learning_rate):
        parser.error("min_learning_rate 必须为有限数，且满足 0 <= min_learning_rate <= learning_rate")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight_decay 必须为有限非负数")
    if not 0 <= args.dropout < 1:
        parser.error("dropout 必须满足 0 <= dropout < 1")
    if args.n_embd % args.num_heads:
        parser.error("n_embd 必须能被 num_heads 整除")
    if not 0 <= args.seed < 2**32:
        parser.error("seed 必须在 0 到 2**32-1 之间")
    return args


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前环境无法使用 CUDA")
    return torch.device(name)


def create_output_dir(output_dir=None):
    """相对路径以项目目录为基准；非空目录一律拒绝，防止旧实验被覆盖。"""
    if output_dir is None:
        local_time = datetime.now(timezone(timedelta(hours=8)))
        output_dir = PROJECT_DIR / "training_runs" / local_time.strftime("%Y%m%d_%H%M%S_%f")
    else:
        output_dir = Path(output_dir)
        if not output_dir.is_absolute():
            output_dir = PROJECT_DIR / output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"拒绝覆盖非空输出目录：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def validation_indices(dataset_length, batch_size, eval_batches):
    """整数等间距选点，覆盖验证文本两端；样本不足时只评估可用窗口。"""
    count = min(dataset_length, batch_size * eval_batches)
    if count == 1:
        return [0]
    return [index * (dataset_length - 1) // (count - 1) for index in range(count)]


def make_loaders(train_dataset, val_dataset, args):
    # 有放回采样允许重复窗口；总采样数恰好覆盖 max_steps 个完整 batch。
    sampler = RandomSampler(
        train_dataset, replacement=True, num_samples=args.max_steps * args.batch_size,
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0,
        generator=torch.Generator().manual_seed(args.seed + 1),
    )
    indices = validation_indices(len(val_dataset), args.batch_size, args.eval_batches)
    val_loader = DataLoader(
        Subset(val_dataset, indices), batch_size=args.batch_size, shuffle=False, num_workers=0,
        generator=torch.Generator().manual_seed(args.seed + 2),
    )
    # 独立 generator 保证创建/遍历验证 loader 不会改变训练 dropout 的随机序列。
    return train_loader, val_loader, indices


def train_step(model, optimizer, batch, device, grad_clip=1.0):
    """完成一次参数更新，返回更新前的 batch loss 与裁剪前梯度范数。"""
    model.train()
    inputs, targets = (tensor.to(device) for tensor in batch)
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)  # [B,T,V]，不能先 softmax 再传交叉熵
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    if not torch.isfinite(loss):
        raise FloatingPointError("训练 loss 非有限值，已停止，未执行本步参数更新")
    loss.backward()
    # error_if_nonfinite 在 optimizer.step 前检查梯度范数，异常时不更新参数。
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=grad_clip, error_if_nonfinite=True,
    )
    optimizer.step()
    return loss.item(), grad_norm.item()


@torch.no_grad()
def evaluate(model, loader, device):
    """固定窗口上的平均每 token 交叉熵，不更新参数，并恢复调用前的模式。"""
    was_training = model.training
    model.eval()
    try:
        loss_sum = 0.0
        token_count = 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError("验证 loss 非有限值")
            # 最后一个 batch 可能较小；按 token 数加权，而非简单平均 batch loss。
            loss_sum += loss.item() * targets.numel()
            token_count += targets.numel()
        if token_count == 0:
            raise ValueError("验证 loader 不能为空")
        return loss_sum / token_count
    finally:
        model.train(was_training)


def save_checkpoint(path, model, optimizer, model_config, chars, step,
                    best_val_loss, val_loss, indices, data_sha256, training_config,
                    scheduler=None, data_info=None):
    payload = {
        "format_version": 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model_config,
        "chars": chars,
        "step": step,
        "best_val_loss": best_val_loss,
        "val_loss": val_loss,
        "validation_indices": indices,
        "data_sha256": data_sha256,
        "training_config": training_config,
    }
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if data_info is not None:
        payload["data_info"] = data_info
    # 同目录临时写入，再替换单个 checkpoint，减少中断时损坏已有权重的机会。
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def plot_metrics(rows, output_dir):
    import matplotlib
    matplotlib.use("Agg")  # 不弹出窗口，训练中也能保存曲线
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.5))
    train_rows = [row for row in rows if row["train_loss"] is not None]
    val_rows = [row for row in rows if row["val_loss"] is not None]
    axis.plot([row["step"] for row in train_rows],
              [row["train_loss"] for row in train_rows], label="Train (interval mean)")
    axis.plot([row["step"] for row in val_rows],
              [row["val_loss"] for row in val_rows], marker="o", label="Validation (fixed sample)")
    axis.set(xlabel="Optimizer step", ylabel="Cross-entropy per token", title="TinyStories GPT")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    try:
        figure.savefig(output_dir / "loss.png", dpi=150)
    finally:
        plt.close(figure)


def run_training(args, train_step_fn=train_step, evaluate_fn=evaluate):
    """正式脚本和练习共用调度/记录框架，练习只替换训练、验证核心。"""
    device = select_device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # 首版明确使用 FP32，不启用 AMP；禁用 TF32 方便理解精度设置。
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train_path = resolve_data_path(args.data_path)
    train_text = load_text(train_path)
    val_path = (ensure_default_validation() if args.val_data_path is None
                else resolve_data_path(args.val_data_path))
    tokenizer, train_dataset, val_dataset = prepare_datasets(
        train_text, load_text(val_path), args.sequence_length)
    del train_text
    model_config = dict(vocab_size=tokenizer.vocab_size, n_embd=args.n_embd,
                        num_heads=args.num_heads, n_layer=args.n_layer,
                        block_size=args.sequence_length, dropout=args.dropout)
    output_dir = create_output_dir(args.output_dir)
    model = GPT(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    # 每次成功更新后推进一次。第一步直接使用初始学习率，不做 warmup。
    # 完成 max_steps 次更新后到达 eta_min；当前脚本到此结束，不进入余弦回升段。
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_steps, eta_min=args.min_learning_rate,
    )
    train_loader, val_loader, indices = make_loaders(train_dataset, val_dataset, args)
    training_config = {key: str(value) if isinstance(value, Path) else value
                       for key, value in vars(args).items()}
    training_config["output_dir"] = str(output_dir)
    training_config.update(data_path=str(train_path), val_data_path=str(val_path))
    data_sha256 = file_sha256(train_path)
    data_info = dict(dataset="TinyStories", data_path=str(train_path), val_data_path=str(val_path),
                     data_sha256=data_sha256, val_data_sha256=file_sha256(val_path),
                     train=train_dataset.statistics(), validation=val_dataset.statistics(),
                     separator=STORY_SEPARATOR, separator_in_vocabulary=False,
                     windows_cross_stories=False, duplicate_check=False,
                     vocabulary_source="train_and_validation_characters")
    config = {
        "model_config": model_config, "training_config": training_config,
        "scheduler_config": {"name": "CosineAnnealingLR", "T_max": args.max_steps,
                             "eta_min": args.min_learning_rate, "warmup_steps": 0},
        "chars": tokenizer.chars, "data_sha256": data_sha256,
        "data_path": str(train_path), "val_data_path": str(val_path),
        "data_info": data_info,
        "train_characters": len(train_dataset.tokens),
        "validation_characters": len(val_dataset.tokens),
        "validation_indices": indices,
        "device": str(device), "dtype": "float32", "torch_version": str(torch.__version__),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"设备：{device}；模型参数：{sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"输出：{output_dir}", flush=True)
    print(f"TinyStories 字符表：{tokenizer.vocab_size}；训练：{train_dataset.statistics()}；"
          f"验证：{val_dataset.statistics()}；不检查重复故事。", flush=True)
    print(f"训练 {args.max_steps} 步，每步 {args.batch_size}×{args.sequence_length} 个 token；"
          f"固定验证 {len(indices)} 个窗口。", flush=True)
    print(f"学习率：余弦衰减 {args.learning_rate:.3e} → {args.min_learning_rate:.3e}，"
          "每次更新后推进，无 warmup。", flush=True)

    started = perf_counter()
    train_seconds = 0.0
    best_val_loss = float("inf")
    rows = []
    # step 是已经完成的 optimizer.step 次数；step 0 还没有更新参数。
    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS)
        writer.writeheader()

        def record(step, train_loss=None, window_steps=0, grad_norm=None, validate=False,
                   learning_rate=None):
            nonlocal best_val_loss
            val_loss = evaluate_fn(model, val_loader, device) if validate else None
            if val_loss is not None:
                improved = val_loss < best_val_loss
                if improved:
                    best_val_loss = val_loss
                checkpoint_args = (model, optimizer, model_config, tokenizer.chars, step,
                                   best_val_loss, val_loss, indices, data_sha256, training_config)
                if improved:
                    save_checkpoint(output_dir / "best.pt", *checkpoint_args,
                                    scheduler=scheduler, data_info=data_info)
                save_checkpoint(output_dir / "last.pt", *checkpoint_args,
                                scheduler=scheduler, data_info=data_info)
            # step 0 记录初始值；其他行记录该步 optimizer.step 实际使用的值。
            # 此时 optimizer 中已经是 scheduler 为下一次更新准备的学习率。
            if learning_rate is None:
                learning_rate = optimizer.param_groups[0]["lr"]
            row = dict(step=step, train_loss=train_loss, train_window_steps=window_steps,
                       val_loss=val_loss, learning_rate=learning_rate,
                       grad_norm=grad_norm, elapsed_seconds=perf_counter() - started,
                       train_seconds=train_seconds)
            rows.append(row)
            writer.writerow(row)
            stream.flush()
            train_text = "--" if train_loss is None else f"{train_loss:.4f}"
            val_text = "--" if val_loss is None else f"{val_loss:.4f}"
            print(f"step {step:4d}/{args.max_steps} | train {train_text} | val {val_text} | "
                  f"lr {learning_rate:.3e} | "
                  f"已用 {row['elapsed_seconds']:.1f}s", flush=True)
            if validate:
                plot_metrics(rows, output_dir)

        record(0, validate=True)
        loss_sum = 0.0
        window_steps = 0
        for step, batch in enumerate(train_loader, start=1):
            step_started = perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            loss, grad_norm = train_step_fn(model, optimizer, batch, device, args.grad_clip)
            # train_step 内已调用 optimizer.step；若更新失败抛错，不会推进 scheduler。
            scheduler.step()
            train_seconds += perf_counter() - step_started
            loss_sum += loss
            window_steps += 1
            validate = step % args.eval_interval == 0 or step == args.max_steps
            if step % args.log_interval == 0 or validate:
                record(step, loss_sum / window_steps, window_steps, grad_norm, validate,
                       learning_rate=learning_rate)
                loss_sum = 0.0
                window_steps = 0
    print(f"完成 {args.max_steps} 步；最佳验证 loss={best_val_loss:.4f}；"
          f"总耗时 {perf_counter() - started:.1f}s，更新计算耗时 {train_seconds:.1f}s。", flush=True)
    return output_dir


if __name__ == "__main__":
    run_training(parse_args())
