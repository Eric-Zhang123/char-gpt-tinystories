"""练习 5：复用正式 Block，自己组装完整的字符级 GPT。"""

from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import (SinusoidalPositionEncoding, TransformerBlock, check_gpt,
                   init_weights, run_demo, validate_config, validate_input)


class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd=128, num_heads=4, n_layer=4,
                 block_size=128, dropout=0.0):
        super().__init__()
        validate_config(dropout, vocab_size=vocab_size, n_embd=n_embd,
                        num_heads=num_heads, n_layer=n_layer, block_size=block_size)
        self.block_size = block_size
        self.vocab_size = vocab_size
        # TODO 1：建立 token_embedding、position_encoding、embedding_dropout。
        # position_encoding 使用 SinusoidalPositionEncoding(n_embd, block_size)，不是 Embedding。
        self.token_embedding=nn.Embedding(vocab_size,n_embd)
        self.position_encoding=SinusoidalPositionEncoding(n_embd,block_size)
        self.embedding_dropout=nn.Dropout(dropout)
        # TODO 2：用 ModuleList 建立 blocks，每层都新建 TransformerBlock。
        self.blocks=nn.ModuleList([TransformerBlock(n_embd,num_heads,block_size,dropout) for _ in range(n_layer)])
        # TODO 3：建立 ln_final、无 bias 的 lm_head，不共享嵌入权重。
        self.ln_final=nn.LayerNorm(n_embd)
        self.lm_head=nn.Linear(n_embd,vocab_size)
        # TODO 4：使用 self.apply(init_weights) 初始化整个模型。
        self.apply(init_weights)

    def forward(self, input_ids):
        validate_input(input_ids, self.block_size)
        # TODO 5：得到字符嵌入，调用 position_encoding(T) 得到固定位置编码。
        # 编码已随模型移动；相加前将其 dtype 匹配为字符嵌入的 dtype。
        _,seq_len=input_ids.shape
        token_vector=self.token_embedding(input_ids)
        position_vector=self.position_encoding(seq_len).to(dtype=token_vector.dtype)
        # TODO 6：字符嵌入 + 正弦/余弦位置编码，经过 embedding_dropout。
        x=self.embedding_dropout(token_vector+position_vector)
        # TODO 7：依次通过所有 Block，然后执行 ln_final。
        for block in self.blocks:
            x=block(x)
        x=self.ln_final(x)
        # TODO 8：经 lm_head 返回 [B,T,V] logits，不要 softmax。
        x=self.lm_head(x)
        return x


if __name__ == "__main__":
    check_gpt(GPT)
    run_demo(GPT)
