"""练习 1：自己实现字符编码器，完成后直接运行本文件。"""


class CharTokenizer:
    def __init__(self, text: str):
        if not text:
            raise ValueError("建立字符表的文本不能为空")
        # TODO：去重并排序，建立 self.chars、self.stoi、self.itos。
        self.chars=sorted(set(text))
        self.stoi={char:index for index,char in enumerate(self.chars)}
        self.itos={index:char for index,char in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        # TODO：返回字符种类数。
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        # TODO：逐字符查表，未知字符抛出 ValueError。
        ids=[]
        for char in text:
            if char not in self.stoi:
                raise ValueError("字符表中不存在该字符")
            ids.append(self.stoi[char])
        return ids

    def decode(self, ids: list[int]) -> str:
        # TODO：逐编号查表并拼接，非法编号抛出 ValueError。
        text=[]
        for index in ids:
            if index not in self.itos:
                raise ValueError("字符表中不存在该index")
            text.append(self.itos[index])
        return "".join(text)


def main():
    text = "Hello GPT!\nHello!"
    tokenizer = CharTokenizer(text)
    ids = tokenizer.encode(text)
    assert tokenizer.chars == sorted(set(text))
    assert tokenizer.vocab_size == len(set(text))
    assert all(0 <= index < tokenizer.vocab_size for index in ids)
    assert tokenizer.decode(ids) == text
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""
    for operation in (lambda: tokenizer.encode("中"),
                      lambda: tokenizer.decode([tokenizer.vocab_size])):
        try:
            operation()
        except ValueError:
            pass
        else:
            raise AssertionError("未知字符或非法编号应抛出 ValueError")
    print("字符表：", tokenizer.chars)
    print("编号：", ids)
    print("还原：", repr(tokenizer.decode(ids)))
    print("练习 1 检查通过！")


if __name__ == "__main__":
    main()
