"""手写多头因果自注意力；直接运行可查看真实文本的形状与权重。

计算流程参考 minGPT，但将合并 QKV 投影拆为三个 Linear 便于阅读：
https://github.com/karpathy/minGPT/blob/master/mingpt/model.py
"""

import math

import torch
from torch import nn

from dataset import demo_batch


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd=128, num_heads=4, block_size=128, dropout=0.0):
        super().__init__()
        for name, value in (("n_embd", n_embd), ("num_heads", num_heads),
                            ("block_size", block_size)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} 必须为正整数")
        if n_embd % num_heads != 0:
            raise ValueError("n_embd 必须能被 num_heads 整除")
        if not 0 <= dropout < 1:
            raise ValueError("dropout 必须满足 0 <= dropout < 1")
        self.n_embd = n_embd
        self.num_heads = num_heads
        self.head_dim = n_embd // num_heads
        self.block_size = block_size

        # 同一输入经不同参数投影，得到不同作用的 Q、K、V。
        # 每个 Linear 同时生成所有头的特征，之后才拆出头维度。
        self.q_proj = nn.Linear(n_embd, n_embd)
        self.k_proj = nn.Linear(n_embd, n_embd)
        self.v_proj = nn.Linear(n_embd, n_embd)
        self.out_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

        # True 表示允许关注，含对角线：每个位置能看到自己。
        # buffer 不参与梯度更新，但会随 .to(device) 自动移动到 GPU。
        mask = torch.ones(block_size, block_size, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def _split_heads(self, x):
        """[B,T,C] -> [B,T,H,D] -> [B,H,T,D]，C=H*D。"""
        batch_size, seq_len, _ = x.shape
        return x.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _attention(self, x,past_kv=None):
        """共用核心：返回 dropout 前的概率及分头后的 V。"""
        if x.ndim != 3:
            raise ValueError("输入必须为 [B,T,C] 三维浮点张量，不能直接传字符编号")
        _, seq_len, channels = x.shape
        if channels != self.n_embd:
            raise ValueError(f"输入通道数应为 {self.n_embd}，实际为 {channels}")
        if not 1 <= seq_len <= self.block_size:
            raise ValueError(f"序列长度必须在 1 到 {self.block_size} 之间")

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))
        # 最后两维相乘：[T,D] @ [D,T] -> [T,T]。
        # scores[b,h,i,j] 表示位置 i 的 Q 与位置 j 的 K 的匹配分数。
        # 除以 sqrt(D) 避免点积随头维度增大而使 softmax 过于尖锐。
        past_len = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.size(-2)

        total_len = past_len + seq_len
        if total_len > self.block_size:
            raise ValueError("缓存与当前输入的总长度超出上下文窗口")

        if past_kv is not None:
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 查询行从 past_len 开始；键列包含旧缓存和本次输入。
        allowed = self.causal_mask[:, :, past_len:total_len, :total_len]
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return weights, (k, v)

    def attention_weights(self, x):
        """返回 [B,H,T,T] 的 dropout 前权重；会重新计算，主要用于观察。"""
        weights, _ = self._attention(x)
        return weights

    def forward(self, x,past_kv=None,*,use_cache=False):
        weights,(k, v) = self._attention(x,past_kv)
        # [B,H,T,T] @ [B,H,T,D] -> [B,H,T,D]。
        # dropout 后的权重行和不保证为 1；检查归一化要用 dropout 前权重。
        context = self.attn_dropout(weights) @ v
        batch_size, _, seq_len, _ = context.shape
        # transpose 改变布局，contiguous 后才能安全地用 view 合并头。
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.n_embd)
        # 输出投影让不同头的信息可以相互混合；本模块不包含残差或 LayerNorm。
        output = self.out_dropout(self.out_proj(context))
        return (output, (k, v)) if use_cache else output


def check_attention(attention_class=CausalSelfAttention, device="cpu"):
    """示例和练习共用的行为检查，不比较随机参数的具体值。"""
    torch.manual_seed(42)
    for heads in (1, 4):
        model = attention_class(n_embd=16, num_heads=heads, block_size=8).to(device)
        model.eval()
        for length in (1, 8):
            x = torch.randn(2, length, 16, device=device, requires_grad=True)
            output = model(x)
            weights = model.attention_weights(x)
            assert output.shape == x.shape
            assert weights.shape == (2, heads, length, length)
            assert torch.isfinite(output).all() and torch.isfinite(weights).all()
            torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights[..., 0]))
            assert torch.count_nonzero(weights.triu(diagonal=1)) == 0
            model.zero_grad(set_to_none=True)
            output.square().mean().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            for name, parameter in model.named_parameters():
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

        # 同一个模型，改变未来输入，前四个位置的输出应该不变。
        with torch.no_grad():
            x = torch.randn(2, 8, 16, device=device)
            changed = x.clone()
            changed[:, 4:] = torch.randn_like(changed[:, 4:]) * 10
            torch.testing.assert_close(model(x)[:, :4], model(changed)[:, :4])
    print(f"检查通过（{device}）：形状、概率归一化、因果性与有限梯度。")


def run_demo(attention_class=CausalSelfAttention):
    """复用步骤 1 的数据：字符编号 -> Embedding -> Attention。"""
    torch.manual_seed(42)
    tokenizer, _, _, (token_ids, _) = demo_batch(sequence_length=32)
    # 演示只用字符嵌入；位置嵌入留到组合 GPT 时实现。
    embedding = nn.Embedding(tokenizer.vocab_size, 128)
    attention = attention_class(n_embd=128, num_heads=4, block_size=128)
    attention.eval()
    with torch.no_grad():
        x = embedding(token_ids)
        output = attention(x)
        # 因果性保证完整序列前四行只依赖前四个位置。
        weights = attention.attention_weights(x[:, :4])
    print("字符编号 [B,T]：", tuple(token_ids.shape))
    print("嵌入向量 [B,T,C]：", tuple(x.shape))
    print("每个 Q/K/V 拆头后 [B,H,T,D]：", (4, 4, 32, 32))
    print("完整注意力权重 [B,H,T,T]：", (4, 4, 32, 32))
    print("输出 [B,T,C]：", tuple(output.shape))
    print("第一个样本前四个字符：", repr(tokenizer.decode(token_ids[0, :4].tolist())))
    print("第一个头的前 4×4 权重（行=查询位置，列=被关注位置）：")
    print(weights[0, 0])
    print("这是随机初始化的权重，尚未学会语言规律。")
    check_attention(attention_class)


if __name__ == "__main__":
    run_demo()
