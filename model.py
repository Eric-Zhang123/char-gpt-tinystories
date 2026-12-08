"""字符级 GPT：从手写 Attention 组合前馈网络、Block 和完整模型。

参考结构：https://github.com/karpathy/minGPT/blob/master/mingpt/model.py
本文件不包含优化器、训练循环、文本生成或 KV Cache。
"""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from attention import CausalSelfAttention
from dataset import demo_batch


def validate_config(dropout=0.0, **dimensions):
    """统一检查构造参数；练习也复用它，专注模型本身。"""
    for name, value in dimensions.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} 必须为正整数")
    if not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
        raise ValueError("dropout 必须满足 0 <= dropout < 1")
    if "num_heads" in dimensions and dimensions["n_embd"] % dimensions["num_heads"]:
        raise ValueError("n_embd 必须能被 num_heads 整除")


class FeedForward(nn.Module):
    """各位置独立地处理特征；位置之间的信息交换由 Attention 负责。"""

    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        validate_config(dropout, n_embd=n_embd)
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # [B,T,C] -> [B,T,4C]
            nn.GELU(),                    # 引入非线性，不能用两个 Linear 简单替代
            nn.Linear(4 * n_embd, n_embd),  # 恢复 C，才能与原输入相加
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)  # [B,T,C] -> [B,T,C]


class TransformerBlock(nn.Module):
    """Pre-LN：先归一化再进入子层，两条残差保留输入信息。"""

    def __init__(self, n_embd, num_heads, block_size, dropout=0.0):
        super().__init__()
        validate_config(dropout, n_embd=n_embd, num_heads=num_heads, block_size=block_size)
        # LayerNorm 在每个位置的 C 维特征上归一化，不跨时间或 batch。
        self.ln1 = nn.LayerNorm(n_embd)
        self.attention = CausalSelfAttention(n_embd, num_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.feed_forward = FeedForward(n_embd, dropout)


    def forward(self, x, past_kv=None, *, use_cache=False):
        attn_result = self.attention(
            self.ln1(x), past_kv=past_kv, use_cache=use_cache
        )
        if use_cache:
            attn_output, present_kv = attn_result
        else:
            attn_output = attn_result

        x = x + attn_output
        x = x + self.feed_forward(self.ln2(x))
        return (x, present_kv) if use_cache else x


def init_weights(module):
    """通过 model.apply 递归初始化；LayerNorm 保持默认 weight=1、bias=0。"""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)


def validate_input(input_ids, block_size):
    if input_ids.ndim != 2:
        raise ValueError("input_ids 必须为 [B,T] 二维张量")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids 必须为 torch.long 字符编号")
    if input_ids.size(0) == 0:
        raise ValueError("batch 不能为空")
    if not 1 <= input_ids.size(1) <= block_size:
        raise ValueError(f"序列长度必须在 1 到 {block_size} 之间")


class SinusoidalPositionEncoding(nn.Module):
    """固定正弦/余弦位置编码；返回 [T,C]，不参与梯度更新。

    原论文第 3.5 节：https://arxiv.org/abs/1706.03762
    PE(pos,2i)   = sin(pos / 10000^(2i/C))
    PE(pos,2i+1) = cos(pos / 10000^(2i/C))
    """

    def __init__(self, n_embd, block_size):
        super().__init__()
        validate_config(n_embd=n_embd, block_size=block_size)
        positions = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)  # [T,1]
        # exp(-log(10000)*2i/C) 与 1/10000^(2i/C) 等价。
        frequencies = torch.exp(
            torch.arange(0, n_embd, 2, dtype=torch.float32) * (-math.log(10000.0) / n_embd)
        )
        angles = positions * frequencies  # [T,ceil(C/2)]，每对维度使用同一频率
        encoding = torch.zeros(block_size, n_embd)
        encoding[:, 0::2] = torch.sin(angles)  # 从 0 开始的偶数维
        # C 为奇数时，奇数维比偶数维少一个；只取所需数量。
        encoding[:, 1::2] = torch.cos(angles[:, :n_embd // 2])
        # buffer 会随 .to(device) 移动，并进入 state_dict；不是可训练 Parameter。
        self.register_buffer("encoding", encoding)

    def forward(self, seq_len,offset=0):
        if type(seq_len) is not int or not 1 <= seq_len <= self.encoding.size(0):
            raise ValueError(f"序列长度必须在 1 到 {self.encoding.size(0)} 之间")
        if type(offset) is not int or offset < 0:
                raise ValueError("位置偏移必须为非负整数")
        end=offset+seq_len
        if end > self.encoding.size(0):
            raise ValueError("位置编码超出上下文窗口")
        return self.encoding[offset:end]  # 只取当前窗口所需的前 T 行


class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd=128, num_heads=4, n_layer=4,
                 block_size=128, dropout=0.0):
        super().__init__()
        validate_config(dropout, vocab_size=vocab_size, n_embd=n_embd,
                        num_heads=num_heads, n_layer=n_layer, block_size=block_size)
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_encoding = SinusoidalPositionEncoding(n_embd, block_size)
        self.embedding_dropout = nn.Dropout(dropout)
        # 每次都构造一个新 Block，不能用 [同一个Block] * n_layer，否则会共享参数。
        self.blocks = nn.ModuleList([
            TransformerBlock(n_embd, num_heads, block_size, dropout)
            for _ in range(n_layer)
        ])
        self.ln_final = nn.LayerNorm(n_embd)
        # 输入嵌入和输出层是独立参数，便于先理解两个不同角色。
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.apply(init_weights)

    def forward(self, input_ids, past_key_values=None, *, use_cache=False):
        validate_input(input_ids, self.block_size)
        _, seq_len = input_ids.shape
# past_key_values = (
#     (k0, v0),  # 第 0 个 TransformerBlock
#     (k1, v1),  # 第 1 个 TransformerBlock
#     # ...
# )
        if past_key_values is None:
            past_key_values = (None,) * len(self.blocks)
            past_len = 0
        else:
            if len(past_key_values) != len(self.blocks):
                raise ValueError("缓存层数必须与 Transformer 层数一致")
            # 上一次完整前向结束后，各层缓存长度相同。
            past_len = past_key_values[0][0].size(-2)

        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_encoding(
            seq_len, offset=past_len
        ).to(dtype=token_vectors.dtype)
        x = self.embedding_dropout(token_vectors + position_vectors)

        present_key_values = []
        for block, past_kv in zip(self.blocks, past_key_values):
            result = block(x, past_kv=past_kv, use_cache=use_cache)
            if use_cache:
                x, present_kv = result
                present_key_values.append(present_kv)
            else:
                x = result

        logits = self.lm_head(self.ln_final(x))
        return (logits, tuple(present_key_values)) if use_cache else logits

def assert_finite_gradients(module):
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, f"{name} 没有梯度"
        assert torch.isfinite(parameter.grad).all(), f"{name} 梯度不是有限值"


def check_position_encoding():
    """逐元素核对公式，包括奇数维与位置 0，确认位置编码不是参数。"""
    for channels in (1, 7, 16):
        module = SinusoidalPositionEncoding(channels, 8)
        expected = torch.tensor([
            [(math.sin if dim % 2 == 0 else math.cos)(
                pos / (10000 ** (2 * (dim // 2) / channels))
            ) for dim in range(channels)]
            for pos in range(8)
        ])
        torch.testing.assert_close(module(8), expected)
        torch.testing.assert_close(module(1), expected[:1])
        assert not list(module.parameters()) and not module.encoding.requires_grad
        assert "encoding" in module.state_dict()
    print("正弦/余弦位置编码检查通过：公式、奇数维与固定 buffer。")


def check_block(feed_forward_class=FeedForward, block_class=TransformerBlock, device="cpu"):
    """练习 4 与示例共用：检查形状、因果性和反向传播。"""
    torch.manual_seed(42)
    for length in (1, 8):
        x = torch.randn(2, length, 16, device=device, requires_grad=True)
        for module in (feed_forward_class(16), block_class(16, 4, 8)):
            module = module.to(device)
            output = module(x)
            assert output.shape == x.shape and torch.isfinite(output).all()
            output.square().mean().backward()
            assert_finite_gradients(module)
        assert x.grad is not None and torch.isfinite(x.grad).all()
    block = block_class(16, 4, 8, dropout=0.2).to(device).eval()
    with torch.no_grad():
        x = torch.randn(2, 8, 16, device=device)
        changed = x.clone()
        changed[:, 4:] = torch.randn_like(changed[:, 4:]) * 10
        torch.testing.assert_close(block(x)[:, :4], block(changed)[:, :4])
    print(f"Block 检查通过（{device}）：形状、因果性、有限梯度。")


def check_gpt(gpt_class=GPT, device="cpu"):
    """练习 5 与示例共用；内存复制权重，不在磁盘保存 checkpoint。"""
    torch.manual_seed(42)
    for layers in (1, 3):
        config = dict(vocab_size=11, n_embd=16, num_heads=4,
                      n_layer=layers, block_size=8, dropout=0.2)
        model = gpt_class(**config).to(device)
        # 收集各 Block 的参数，确保不同层间不存在同一参数对象。
        identities = [id(p) for block in model.blocks for p in block.parameters()]
        assert len(identities) == len(set(identities)), "Block 意外共享参数"
        assert model.token_embedding.weight is not model.lm_head.weight
        for length in (1, 8):
            model.zero_grad(set_to_none=True)
            ids = torch.randint(11, (2, length), device=device)
            targets = torch.randint(11, (2, length), device=device)
            logits = model(ids)
            assert logits.shape == (2, length, 11)
            loss = F.cross_entropy(logits.reshape(-1, 11), targets.reshape(-1))
            assert torch.isfinite(loss)
            loss.backward()
            assert_finite_gradients(model)

        model.eval()  # 关闭 dropout 才能比较两次前向传播。
        with torch.no_grad():
            ids = torch.randint(11, (2, 8), device=device)
            changed = ids.clone()
            changed[:, 4:] = (changed[:, 4:] + 1) % 11
            expected = model(ids)
            torch.testing.assert_close(expected[:, :4], model(changed)[:, :4])
            restored = gpt_class(**config).to(device)
            restored.load_state_dict(copy.deepcopy(model.state_dict()))
            restored.eval()
            torch.testing.assert_close(expected, restored(ids))
            assert all(buffer.device == ids.device for buffer in model.buffers())
    print(f"GPT 检查通过（{device}）：形状、梯度、因果性、独立层与权重恢复。")


def check_invalid_inputs():
    """用小模型检查常见配置/形状错误，避免训练开始后才发现问题。"""
    constructors = [
        lambda: FeedForward(0),
        lambda: FeedForward(16, dropout=float("nan")),
        lambda: TransformerBlock(15, 4, 8),
        lambda: TransformerBlock(16, 0, 8),
    ]
    for options in ({"vocab_size": 0}, {"n_embd": -1}, {"n_embd": 16.5},
                    {"num_heads": True}, {"n_layer": 0}, {"block_size": 0},
                    {"n_embd": 15}, {"dropout": -0.1}, {"dropout": 1.0}):
        config = dict(vocab_size=11, n_embd=16, num_heads=4, n_layer=1, block_size=8)
        config.update(options)
        constructors.append(lambda config=config: GPT(**config))
    model = GPT(11, n_embd=16, n_layer=1, block_size=8)
    inputs = [torch.zeros(8, dtype=torch.long), torch.zeros(2, 8),
              torch.zeros(2, 0, dtype=torch.long), torch.zeros(2, 9, dtype=torch.long),
              torch.zeros(0, 8, dtype=torch.long), torch.zeros(2, 8, 1, dtype=torch.long)]
    operations = constructors + [lambda x=x: model(x) for x in inputs]
    for operation in operations:
        try:
            operation()
        except ValueError:
            pass
        else:
            raise AssertionError("非法配置或输入没有报错")
    print("非法配置、输入维度、类型、空输入及超长序列检查通过。")


def run_demo(gpt_class=GPT):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, _, _, batch = demo_batch(sequence_length=32)
    input_ids, targets = (tensor.to(device) for tensor in batch)
    model = gpt_class(tokenizer.vocab_size).to(device)
    print("设备：", device)
    if device.type == "cuda":
        print("GPU：", torch.cuda.get_device_name(device))
    print(model)
    print(f"参数总量：{sum(p.numel() for p in model.parameters()):,}")
    print("字符编号：", tuple(input_ids.shape))
    # 临时 hook 观察真实 forward 的中间输出，而不是重写另一份模型计算。
    def print_shape(name):
        def hook(module, inputs, output):
            print(f"{name}：{tuple(output.shape)}")
        return hook

    observed = [("字符嵌入", model.token_embedding),
                ("正弦/余弦位置编码（广播前）", model.position_encoding),
                ("嵌入相加及 dropout", model.embedding_dropout)]
    observed += [(f"Block {i + 1}", block) for i, block in enumerate(model.blocks)]
    observed += [("最终 LayerNorm", model.ln_final), ("logits", model.lm_head)]
    handles = [module.register_forward_hook(print_shape(name)) for name, module in observed]
    try:
        logits = model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), targets.reshape(-1))
    assert logits.shape == (4, 32, tokenizer.vocab_size)
    assert torch.isfinite(loss)
    loss.backward()
    assert_finite_gradients(model)
    print(f"真实 batch 交叉熵：{loss.item():.4f}；均匀预测参考 ln(V)：{math.log(tokenizer.vocab_size):.4f}")
    print("真实 batch 反向传播通过；未执行参数更新，也未进行训练。")


if __name__ == "__main__":
    check_position_encoding()
    run_demo()
    check_block()
    check_gpt()
    check_invalid_inputs()
    if torch.cuda.is_available():
        check_block(device="cuda")
        check_gpt(device="cuda")
