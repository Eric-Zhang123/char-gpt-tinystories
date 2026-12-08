"""加载字符级 GPT 做英文续写；默认终端循环，--prompt 可单次生成。"""

import argparse
import math
from pathlib import Path
import sys

import torch

from model import GPT
from tokenizer import CharTokenizer


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    PROJECT_DIR / "training_runs" / "tinystories_l6_d384_h6_30k_20261123_152613_019931" / "best.pt"
)


def validate_sampling(max_new_tokens, temperature, top_k):
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("max_new_tokens 必须为正整数")
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须为有限非负数；0 表示贪心选择")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k 必须为非负整数；0 表示使用全词表")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--prompt", default=None, help="给定时只生成一次；未给定则进入终端循环")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    try:
        validate_sampling(args.max_new_tokens, args.temperature, args.top_k)
    except ValueError as exc:
        parser.error(str(exc))
    if not 0 <= args.seed < 2**32:
        parser.error("seed 必须在 0 到 2**32-1 之间")
    return args


def load_model(checkpoint_path=DEFAULT_CHECKPOINT, device="auto"):
    """从权重恢复模型与字符表；不读取或下载训练数据。"""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前环境无法使用 CUDA")
    path = Path(checkpoint_path)
    if not path.is_absolute():
        path = PROJECT_DIR / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"权重文件不存在：{path}；可用 --checkpoint 指定其他权重")
    try:
        # 先在 CPU 读取，随后只把模型移到目标设备；不会把优化器状态移入显存。
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint 必须是包含模型配置、字符表和权重的字典")
        config = checkpoint["model_config"]
        chars = checkpoint["chars"]
        if not isinstance(chars, list) or not chars or any(
            not isinstance(char, str) or len(char) != 1 for char in chars
        ):
            raise ValueError("chars 必须是非空的单字符列表")
        tokenizer = CharTokenizer("".join(chars))
        # 不能擅自重排 checkpoint 中的编号，否则同一权重会对应错误字符。
        if tokenizer.chars != chars:
            raise ValueError("checkpoint 字符表有重复或顺序与编码器不一致")
        if config["vocab_size"] != tokenizer.vocab_size:
            raise ValueError("模型 vocab_size 与 checkpoint 字符表大小不一致")
        model = GPT(**config)
        model.load_state_dict(checkpoint["model"], strict=True)
        model = model.to(device).eval()
    except Exception as exc:
        raise ValueError(f"无法加载权重 {path}：{exc}") from exc
    info = {"path": str(path), "step": checkpoint.get("step"), "val_loss": checkpoint.get("val_loss")}
    return model, tokenizer, info


def encode_prompt(tokenizer, prompt):
    if not isinstance(prompt, str):
        raise ValueError("prompt 必须是字符串")
    prompt = prompt if prompt else "\n"
    unknown = sorted(set(prompt) - set(tokenizer.chars))
    if unknown:
        display = ", ".join(repr(char) for char in unknown)
        raise ValueError(f"词表中不存在这些字符：{display}；请输入词表内的英文、标点或换行")
    return tokenizer.encode(prompt)


def sample_next_token(logits, temperature=0.8, top_k=20, generator=None):
    """输入 [B,V] 分数，返回 [B,1] 编号；采样不改变原 logits。"""
    validate_sampling(1, temperature, top_k)
    if not torch.isfinite(logits).all():
        raise ValueError("生成 logits 非有限值，已停止生成")
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    scaled = logits / temperature
    if not torch.isfinite(scaled).all():
        raise ValueError("temperature 缩放后分数非有限，请使用更大的 temperature")
    if top_k > 0:
        # 只在分数最高的 k 个字符间采样，再映射回原词表编号。
        values, choices = torch.topk(scaled, min(top_k, scaled.size(-1)), dim=-1)
    else:
        values = scaled
        choices = None
    probabilities = torch.softmax(values, dim=-1)
    if not torch.isfinite(probabilities).all() or (probabilities.sum(dim=-1) <= 0).any():
        raise ValueError("生成概率无效，已停止生成")
    selected = torch.multinomial(probabilities, num_samples=1, generator=generator)
    return selected if choices is None else choices.gather(-1, selected)


@torch.inference_mode()
def generate_text(model, tokenizer, prompt, max_new_tokens=200,
                  temperature=0.8, top_k=20, generator=None):
    """返回新增文本，保留完整历史，但每次只使用最后 block_size 个字符。"""
    validate_sampling(max_new_tokens, temperature, top_k)
    prompt_ids = encode_prompt(tokenizer, prompt)
    device = next(model.parameters()).device
    model.eval()  # 禁用 dropout，生成时不能处于训练模式
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prefix_length = ids.size(1)
    for _ in range(max_new_tokens):
        # 每次对窗口重新计算，位置编码自动从 0 开始；此处尚未使用 KV Cache。
        context = ids[:, -model.block_size:]
        logits = model(context)[:, -1, :]  # 只取最后一个位置，预测紧随其后的字符
        next_id = sample_next_token(logits, temperature, top_k, generator)
        ids = torch.cat((ids, next_id), dim=1)
    # 不把用户提示词再次当成生成结果返回；空输入的起始换行也不返回。
    return tokenizer.decode(ids[0, prefix_length:].tolist())


def interactive_loop(model, tokenizer, args, generator, generate_fn=generate_text):
    print("输入英文开头，模型会接着写；这是续写模型，不是问答助手。")
    print("空输入以换行开始；/exit 或 /quit 退出。每轮输入独立。")
    while True:
        try:
            prompt = input("\n英文开头> ")
            if prompt.strip() in ("/exit", "/quit"):
                break
            try:
                continuation = generate_fn(model, tokenizer, prompt, args.max_new_tokens,
                                           args.temperature, args.top_k, generator)
            except ValueError as exc:
                print(f"输入或生成错误：{exc}；请重新输入。")
                continue
            print("续写：\n" + continuation)
        except (EOFError, KeyboardInterrupt):
            break
    print("\n已退出。")


def main(argv=None, generate_fn=generate_text):
    args = parse_args(argv)
    try:
        # 种子只在启动时初始化一次，连续交互不会反复生成同一条随机序列。
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, tokenizer, info = load_model(args.checkpoint, args.device)
        device = next(model.parameters()).device
        generator = torch.Generator(device=device).manual_seed(args.seed)
        print(f"权重：{info['path']}（step {info['step']}，val loss {info['val_loss']}）")
        print(f"设备：{device}；上下文：{model.block_size} 字符；词表：{tokenizer.vocab_size} 字符。")
        if args.prompt is None:
            interactive_loop(model, tokenizer, args, generator, generate_fn)
        else:
            continuation = generate_fn(model, tokenizer, args.prompt, args.max_new_tokens,
                                       args.temperature, args.top_k, generator)
            print("输入：", repr(args.prompt if args.prompt else "\n"))
            print("续写：\n" + continuation)
        return 0
    except KeyboardInterrupt:
        print("\n已退出。")
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
