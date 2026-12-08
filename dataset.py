"""TinyStories 数据：独立训练/验证文件，窗口不跨故事。"""
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler
from tokenizer import CharTokenizer

PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_DIR / "data" / "tinystories_50mb.txt"
VAL_PATH = PROJECT_DIR / "data" / "tinystories_valid_1mb.txt"
STORY_SEPARATOR = "<|endoftext|>"
SOURCE_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
VAL_URL = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
           f"{SOURCE_REVISION}/TinyStories-valid.txt")

def resolve_data_path(path):
    path = Path(path)
    return (path if path.is_absolute() else PROJECT_DIR / path).resolve()

def load_text(path):
    """只读非空 UTF-8 文件，不以其他数据代替缺失文件。"""
    path = resolve_data_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"故事文件不存在：{path}")
    text = path.read_bytes().decode("utf-8")
    if not text.strip():
        raise ValueError(f"故事文件为空：{path}")
    return text

def parse_stories(text):
    """分隔符只表示故事边界，不作为预测目标；不检查重复故事。"""
    parts = text.split(STORY_SEPARATOR)
    if parts[-1].strip():
        raise ValueError("故事文件末尾缺少 <|endoftext|>，存在未结束的故事")
    stories = [part.strip("\r\n") for part in parts[:-1] if part.strip()]
    if not stories:
        raise ValueError("故事文件没有有效故事")
    return stories

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def ensure_default_validation():
    """仅为默认验证路径下载约 1MB，并停在完整故事边界。"""
    if VAL_PATH.exists():
        parse_stories(load_text(VAL_PATH))
        return VAL_PATH
    VAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = VAL_PATH.with_suffix(".txt.part")
    marker = STORY_SEPARATOR.encode("ascii")
    written = count = 0
    buffer = b""
    created = False
    print("下载 TinyStories 官方验证子集（约 1MB）……", flush=True)
    try:
        with temporary.open("xb") as stream:
            created = True
            download_url = VAL_URL
            try:
                response = urlopen(download_url, timeout=30)
            except URLError:
                # 同一仓库、同一固定版本的镜像；不关闭 TLS 证书验证。
                download_url = VAL_URL.replace("https://huggingface.co/", "https://hf-mirror.com/")
                print("官方连接失败，尝试同版本镜像。", flush=True)
                response = urlopen(download_url, timeout=60)
            with response:
                while written < 1_000_000:
                    chunk = response.read(65536)
                    if not chunk:
                        raise RuntimeError("官方验证文件提前结束，未达到目标大小")
                    buffer += chunk
                    while marker in buffer and written < 1_000_000:
                        story, buffer = buffer.split(marker, 1)
                        story = story.strip(b"\r\n")
                        if not story.strip():
                            continue
                        story.decode("utf-8")
                        record = story + b"\n" + marker + b"\n"
                        stream.write(record)
                        written += len(record)
                        count += 1
        parse_stories(load_text(temporary))
        info = dict(dataset="roneneldan/TinyStories", source_split="validation",
                    revision=SOURCE_REVISION, source_url=VAL_URL, bytes=written,
                    download_url=download_url, stories=count, sha256=file_sha256(temporary),
                    selection="prefix ending at a complete story, at least 1,000,000 bytes")
        temporary.replace(VAL_PATH)
        VAL_PATH.with_suffix(".json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        if created and temporary.exists():
            temporary.unlink()
        raise
    return VAL_PATH

class StoryDataset(Dataset):
    def __init__(self, stories, tokenizer, sequence_length):
        if type(sequence_length) is not int or sequence_length <= 0:
            raise ValueError("sequence_length 必须为正整数")
        self.sequence_length = sequence_length
        self.offsets = [0]
        self.cumulative_windows = [0]
        self.short_stories = 0
        for story in stories:
            self.offsets.append(self.offsets[-1] + len(story))
            windows = max(len(story) - sequence_length, 0)
            self.cumulative_windows.append(self.cumulative_windows[-1] + windows)
            self.short_stories += int(windows == 0)
        if not self.cumulative_windows[-1]:
            raise ValueError(f"数据过短：没有长度至少为 {sequence_length + 1} 的故事")
        self.story_count = len(stories)
        # 预分配紧凑 int32 编号；逐篇编码，避免全语料 Python 编号列表。
        self.tokens = torch.empty(self.offsets[-1], dtype=torch.int32)
        for i, story in enumerate(stories):
            self.tokens[self.offsets[i]:self.offsets[i + 1]] = torch.tensor(
                tokenizer.encode(story), dtype=torch.int32)

    def __len__(self):
        return self.cumulative_windows[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError("样本索引超出范围")
        # 二分定位故事，再换算故事内部起点；零窗口故事自动跳过。
        i = bisect_right(self.cumulative_windows, index) - 1
        start = self.offsets[i] + index - self.cumulative_windows[i]
        window = self.tokens[start:start + self.sequence_length + 1].long()
        return window[:-1], window[1:]

    def statistics(self):
        return dict(stories=self.story_count, short_stories=self.short_stories,
                    characters=self.tokens.numel(), windows=len(self))

def prepare_datasets(train_text, val_text, sequence_length):
    train_stories, val_stories = parse_stories(train_text), parse_stories(val_text)
    # 完整训练/验证故事只用于确定字符集合；按用户要求不检查或删除重复故事。
    characters = set()
    for story in train_stories + val_stories:
        characters.update(story)
    tokenizer = CharTokenizer("".join(sorted(characters)))
    return (tokenizer, StoryDataset(train_stories, tokenizer, sequence_length),
            StoryDataset(val_stories, tokenizer, sequence_length))

def demo_batch(sequence_length=32, batch_size=4):
    tokenizer, train, val = prepare_datasets(
        load_text(TRAIN_PATH), load_text(ensure_default_validation()), sequence_length)
    # 仅采样一批，不为数千万窗口建立完整随机排列。
    sampler = RandomSampler(train, replacement=True, num_samples=batch_size,
                            generator=torch.Generator().manual_seed(42))
    loader = DataLoader(train, batch_size=batch_size, sampler=sampler,
                        generator=torch.Generator().manual_seed(43))
    return tokenizer, train, val, next(iter(loader))

def main():
    tokenizer, train, val, (x, y) = demo_batch()
    assert x.dtype == y.dtype == torch.long
    assert x.shape == y.shape == (4, 32)
    assert torch.equal(x[:, 1:], y[:, :-1])
    sample = tokenizer.decode(x[0].tolist())
    assert tokenizer.decode(tokenizer.encode(sample)) == sample
    print(f"训练文件：{TRAIN_PATH}；验证文件：{VAL_PATH}")
    print(f"字符表：{tokenizer.vocab_size}；训练：{train.statistics()}；验证：{val.statistics()}")
    print(f"x.shape={tuple(x.shape)}, y.shape={tuple(y.shape)}, dtype={x.dtype}")
    print("输入编号：", x, "标签编号：", y)
    print("第一条输入：", repr(sample))
    print("第一条标签：", repr(tokenizer.decode(y[0].tolist())))
    for a, b in zip(x[0, :8], y[0, :8]):
        print(f"{tokenizer.decode([a.item()])!r} -> {tokenizer.decode([b.item()])!r}")
    print("检查通过：每个窗口均来自单篇故事。")

if __name__ == "__main__":
    main()
