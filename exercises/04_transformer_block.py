"""练习 4：复用正式 Attention，自己组装前馈网络和 Pre-LN Block。"""

from pathlib import Path
import sys

from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import CausalSelfAttention
from model import check_block, validate_config


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        validate_config(dropout, n_embd=n_embd)
        # TODO 1：建立 self.net：C -> 4C -> GELU -> C -> Dropout。
        # 注意：GELU 应放在两个 Linear 之间。
        self.net=nn.Sequential(
            nn.Linear(n_embd,4*n_embd),
            nn.GELU(),
            nn.Linear(4*n_embd,n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # TODO 2：把输入送进前馈网络，返回 [B,T,C]。
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd, num_heads, block_size, dropout=0.0):
        super().__init__()
        validate_config(dropout, n_embd=n_embd, num_heads=num_heads, block_size=block_size)
        self.attention = CausalSelfAttention(n_embd, num_heads, block_size, dropout)
        # TODO 3：建立 ln1、ln2 和本文件中自己实现的 FeedForward。
        self.ln1=nn.LayerNorm(n_embd)
        self.ln2=nn.LayerNorm(n_embd)
        self.ff=FeedForward(n_embd,dropout)

    def forward(self, x):
        # TODO 4：先 ln1，再 attention，再与输入相加。
        # TODO 5：对更新后的 x 做 ln2、feed_forward，再次残差相加。
        x=x+self.attention(self.ln1(x))
        x=x+self.ff(self.ln2(x))
        return x


if __name__ == "__main__":
    # 检查你自己写的两个类，不会代替你完成核心代码。
    check_block(FeedForward, TransformerBlock)
