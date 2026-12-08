"""练习 3：手写多头因果自注意力。先尝试，再对照主目录示例。"""

from pathlib import Path
import sys
import math
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import run_demo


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
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)
        mask = torch.ones(block_size, block_size, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))
        # TODO 1：建立 q_proj、k_proj、v_proj、out_proj，都是 Linear(C,C)。
        self.q_proj=nn.Linear(n_embd,n_embd)
        self.k_proj=nn.Linear(n_embd,n_embd)
        self.v_proj=nn.Linear(n_embd,n_embd)
        self.out_proj=nn.Linear(n_embd,n_embd)

    def _split_heads(self, x):
        # TODO 2：[B,T,C] -> [B,T,H,D] -> [B,H,T,D]。
        batch_size,seq_len,_=x.shape
        return x.reshape(batch_size,seq_len,self.num_heads,self.head_dim).transpose(1,2)

    def _attention(self, x):
        if x.ndim != 3:
            raise ValueError("输入必须为 [B,T,C] 三维张量")
        _, seq_len, channels = x.shape
        if channels != self.n_embd or not 1 <= seq_len <= self.block_size:
            raise ValueError("输入通道数或序列长度不合法")
        # TODO 3：投影并拆头，得到 q、k、v。
        q=self._split_heads(self.q_proj(x))
        k=self._split_heads(self.k_proj(x))
        v=self._split_heads(self.v_proj(x))
        # TODO 4：计算缩放点积，注意除以 sqrt(head_dim)，不是 sqrt(n_embd)。
        scores=(q @ k.transpose(-2,-1))/math.sqrt(self.head_dim)
        # TODO 5：裁剪 causal_mask，将不允许关注的位置填为 -inf。
        allow=self.causal_mask[:,:,:seq_len,:seq_len]
        scores=scores.masked_fill(~allow,float('-inf'))
        # TODO 6：在最后一维 softmax，返回 dropout 前的 weights 和 v。
        weights=torch.softmax(scores,dim=-1)
        return weights,v

    def attention_weights(self, x):
        weights, _ = self._attention(x)
        return weights

    def forward(self, x):
        weights, v = self._attention(x)
        # TODO 7：weights 经过 attn_dropout 后，与 v 相乘。
        weights=self.attn_dropout(weights)
        out=weights @ v
        batch_size,_,seq_len,_=out.shape
        # TODO 8：合头回 [B,T,C]，输出投影后再使用 out_dropout。
        out=out.transpose(1,2).reshape(batch_size,seq_len,self.n_embd)
        return self.out_dropout(self.out_proj(out))


if __name__ == "__main__":
    # 使用你自己的类运行相同演示与检查，不会代替你完成核心实现。
    run_demo(CausalSelfAttention)
