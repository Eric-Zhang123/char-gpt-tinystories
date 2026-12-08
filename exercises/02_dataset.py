"""练习 2：复用正式 tokenizer，只练习窗口和 batch。"""

from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Dataset

# 支持从任意工作目录直接运行；复用主目录的数据读取和 tokenizer。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import load_text
from tokenizer import CharTokenizer


class ShakespeareDataset(Dataset):
    def __init__(self, token_ids: list[int], sequence_length: int):
        if sequence_length <= 0:
            raise ValueError("sequence_length 必须为正整数")
        if len(token_ids) < sequence_length + 1:
            raise ValueError("数据过短，无法构造一个完整的输入和标签")
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        # TODO：长度 N 的序列，能取出多少个长度 T+1、步长 1 的窗口？
        return len(self.tokens)-self.sequence_length

    def __getitem__(self, index: int):
        if index < 0 or index >= len(self):
            raise IndexError("样本索引超出范围")
        # TODO：取 T+1 个编号，构造错开一位的 x、y。
        window=self.tokens[index:index+self.sequence_length+1]
        x=window[:-1]
        y=window[1:]
        return x,y

def make_loader(dataset, batch_size: int):
    # TODO：返回 DataLoader，shuffle=True、num_workers=0，使用种子 42。
    loader=DataLoader(
        dataset,batch_size,shuffle=True,num_workers=0
    )
    return loader


def main():
    # 先手算：abcde、T=3，应有 abc->bcd 和 bcd->cde 两个样本。
    small_tokenizer = CharTokenizer("abcde")
    small = ShakespeareDataset(small_tokenizer.encode("abcde"), 3)
    assert len(small) == 2
    for index, (input_text, target_text) in enumerate(
        [("abc", "bcd"), ("bcd", "cde")]
    ):
        x, y = small[index]
        assert small_tokenizer.decode(x.tolist()) == input_text
        assert small_tokenizer.decode(y.tolist()) == target_text

    text = load_text()
    tokenizer = CharTokenizer(text)
    split_index = int(len(text) * 0.9)
    train_dataset = ShakespeareDataset(tokenizer.encode(text[:split_index]), 32)
    val_dataset = ShakespeareDataset(tokenizer.encode(text[split_index:]), 32)
    x, y = next(iter(make_loader(train_dataset, batch_size=4)))
    assert x.shape == y.shape == (4, 32)
    assert x.dtype == y.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])
    print(f"训练窗口：{len(train_dataset)}；验证窗口：{len(val_dataset)}")
    print("输入编号：\n", x)
    print("标签编号：\n", y)
    print("第一个输入：", repr(tokenizer.decode(x[0].tolist())))
    print("第一个标签：", repr(tokenizer.decode(y[0].tolist())))
    print("练习 2 检查通过！")


if __name__ == "__main__":
    main()
