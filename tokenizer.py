"""字符级编码器：一个字符对应一个整数，不涉及分词模型。"""


class CharTokenizer:
    def __init__(self, text: str):
        if not text:
            raise ValueError("建立字符表的文本不能为空")
        # set 去重，sorted 固定顺序，避免每次运行的字符编号发生变化。
        self.chars = sorted(set(text))
        self.stoi = {char: index for index, char in enumerate(self.chars)}
        self.itos = {index: char for index, char in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        """字符种类数，不是文本的总长度。"""
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """把字符串转换为整数列表，保留空格、大小写和换行。"""
        ids = []
        for char in text:
            if char not in self.stoi:
                raise ValueError(f"字符表中不存在字符：{char!r}")
            ids.append(self.stoi[char])
        return ids

    def decode(self, ids: list[int]) -> str:
        """把整数列表转换回字符串。"""
        chars = []
        for index in ids:
            if index not in self.itos:
                raise ValueError(f"字符表中不存在编号：{index!r}")
            chars.append(self.itos[index])
        return "".join(chars)
