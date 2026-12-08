# 简易字符级 GPT：TinyStories

这是一个使用 PyTorch 实现的字符级 GPT 学习项目。根目录提供模型、训练和生成入口，`exercises/` 保存练习，`experiments/` 保存性能实验脚本。

[性能测试报告](docs/PERFORMANCE_REPORT.md) 包含训练显存、训练耗时和 KV Cache 解码速度的对照。

## 环境与本地文件

在 VS Code 中选择装有 PyTorch 和 Matplotlib 的 Python 解释器（本项目使用 Python 3.11），从仓库根目录运行下文命令。CUDA 实验需要兼容的 NVIDIA 驱动和 PyTorch CUDA 构建，安装方式见 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)。阅读报告、重绘归档结果和运行单元测试不需要模型权重。

仓库不附带语料或 checkpoint。训练前准备下文指定的语料；生成时用 `--checkpoint` 指向实际权重。解码基准和 CPU 缓存检查默认使用下文所列 30,000 步权重的本地路径，运行前需准备兼容权重。

## 数据与故事窗口

- 训练：`data/tinystories_50mb.txt`，取 [TinyStories 官方训练文本](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-train.txt) 达到 50,000,000 UTF-8 字节后的首个完整故事边界；原实验子集有 55,359 篇完整故事。
- 验证：`data/tinystories_valid_1mb.txt`，从官方独立 validation 文本取约 1MB 完整故事；来源为同一固定版本的 [TinyStories 官方验证文本](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-valid.txt)；准备验证子集后，本地同名 JSON 记录来源与哈希。
- 默认验证文件缺失时自动流式下载；官方连接失败时尝试 hf-mirror 同仓库固定版本，元数据记录实际下载地址。显式指定文件缺失则报错，不替换成其他数据。
- 文件使用 UTF-8，每篇以 `<|endoftext|>` 结束。这个字符串用于分隔故事，不作为训练 token；故事内部大小写、空格、标点和换行保留，边界处空白行去除。
- 不检查或删除重复故事，不再从一份文本按 90/10 划分。训练、验证保持各自文件。
- 一个长度 N 的故事产生 `max(N-T, 0)` 个窗口，窗口绝不跨故事；短于 T+1 的故事不产生样本（当前 T=512，至少需要 513 字符），日志报告数量。窗口长度为 T，不要求是完整句子。
- 字符表由训练和验证故事的字符并集排序确定。验证文本只参与确定字符集合，不混入训练窗口。
- CPU 以 int32 存储编号，使用累计窗口数和二分查找定位故事；取样时转 torch.long。不会预先保存全部窗口或建立全语料 Python 编号列表。

```text
故事片段：a b c d
输入 x：  a b c
标签 y：  b c d
```

运行数据演示，会输出 [4,32] 的输入、标签、解码和前 8 个预测关系：

```powershell
python -X utf8 dataset.py
```

## 阅读顺序与模型

按 tokenizer.py → dataset.py → attention.py → model.py → train.py → generate.py 阅读。先理解编号与错位标签，再跟踪形状，最后看训练循环。

```text
字符编号 [B,T]
 → 字符 Embedding + 固定正弦/余弦位置编码 [B,T,C]
 → Dropout → Pre-LN TransformerBlock × L
 → 最终 LayerNorm → Linear(C,V) → logits [B,T,V]
```

每个 Block：`x = x + attention(ln1(x))`，再 `x = x + feed_forward(ln2(x))`。前馈网络为 C→4C→GELU→C→Dropout，各层独立。手写 Attention 使用 Q/K/V 投影、拆头、缩放点积、未来位置遮罩、softmax 和合头。遮罩与固定位置编码注册为 buffer，随模型移动到 GPU。位置编码不训练，字符 Embedding 可训练，输入输出权重不共享。

GPT 的 forward 只返回 logits。交叉熵直接接收 logits，不要先 softmax；展平 B、T 后计算每个位置下一字符的平均损失。参考 minGPT：https://github.com/karpathy/minGPT/blob/master/mingpt/model.py

```powershell
python -X utf8 attention.py
python -X utf8 model.py
```

## 训练命令与默认配置

默认 6 层、6 头、384 维、上下文 512、dropout 0.1，batch size 16，FP32。设备自动选择 CUDA，否则 CPU。固定随机种子 42，AdamW 初始学习率 3e-4、weight decay 0.01、梯度裁剪最大范数 1.0。

正式 30,000 步（从随机初始化训练）：

```powershell
python -u -X utf8 train.py
```

短检查及自定义文件：

```powershell
python -X utf8 train.py --max-steps 2 --eval-interval 1 --eval-batches 1
python -X utf8 train.py --data-path data/tinystories_50mb.txt --val-data-path data/tinystories_valid_1mb.txt
```

所有数据和输出相对路径以项目目录解析。自定义文件同样必须使用完整故事分隔格式。修改数据集后从头训练，不使用旧莎士比亚权重；当前没有恢复训练命令。本轮显存检查按 batch size 16、8、4 依次尝试；回退时将 --eval-batches 设为 640/batch_size，维持 640 个验证窗口。没有梯度累积，回退会减少每步字符目标数。

一个 step 是一次参数更新，不是完整遍历数据的 epoch。有放回随机抽窗口，每步处理 16×512=8192 个字符目标。验证固定选取均匀覆盖验证窗口编号的 40 个 batch（默认共 640 个窗口），使用 eval 和 no_grad，按 token 数加权平均后恢复原模式。它是固定子集评估，且长故事会贡献更多窗口。更换数据或上下文后，loss 不应直接与旧实验作严格对比。

```text
训练模式 → 移动 batch → 清梯度 → 前向 → 交叉熵
 → 有限值检查 → backward → 裁剪/检查梯度 → optimizer.step → scheduler.step
```

loss 或梯度非有限时停止，不继续更新。训练 loss 包含 dropout，验证关闭 dropout，两者条件不同。梯度范数记录的是裁剪前的值。

### 余弦 scheduler，无 warmup

使用 CosineAnnealingLR，T_max=max_steps，eta_min 由 --min-learning-rate 设置，默认 1e-5。第一步直接使用初始 3e-4；每次成功参数更新后推进一次，验证不推进。完成最后一次更新后到达最低值，脚本结束，不进入回升阶段。

终端与 CSV 记录本步更新实际使用的学习率；step 0 记录初始值。最后一步实际使用到达最低值之前的学习率。短跑也在自身 max_steps 内完成整段衰减，不能当作长训同样步数的等价前缀。

## 结果与续写

`training_runs/` 存训练记录和权重，`benchmark_results/batch_size_seq_len/` 存历史 batch × 序列长度测速结果，相关脚本在 `experiments/`，交接笔记在 `docs/`。已有实验配置和报告保留原始记录，其中的旧路径请以当前目录为准。

`--checkpoint`、`--data-path`、`--val-data-path` 和 `--output-dir` 的相对路径以项目根目录为准，不随终端当前目录变化。

每次创建独立 `training_runs/<北京时间时间戳>/`，--output-dir 可指定位置，拒绝覆盖非空目录：

| 文件 | 用途 |
|---|---|
| config.json | 模型、训练、scheduler、字符表、实际训练/验证路径和哈希、故事统计及窗口规则 |
| metrics.csv / loss.png | 区间平均训练 loss、固定验证 loss、学习率、梯度范数与耗时 |
| best.pt | 验证 loss 最低的状态，包括 step 0 候选 |
| last.pt | 最近验证点的状态，可能落后于中断前最后一次更新 |

checkpoint 保存模型、优化器、scheduler、字符表、步数、验证窗口和 data_info。elapsed_seconds 是墙钟耗时；train_seconds 仅累计更新计算耗时，不含数据准备、取样、验证、保存与绘图。

生成必须显式选择故事模型，把下面的目录替换成本次训练输出：

```powershell
python -X utf8 generate.py --checkpoint training_runs/本次目录/best.pt --prompt 'Once upon a time' --temperature 0.7
```

generate.py 的默认值保持当前设置，不会自动选择新实验；使用本轮权重须显式传入 --checkpoint。生成从 checkpoint 恢复配置和词表，不读取训练文件。当前默认新生成 400 字符，top-k 20，temperature 0.8；temperature 0 为贪心，top-k 0 使用全部词表。未传 --prompt 时进入终端循环，每次输入独立；空输入使用换行，/exit、/quit、EOF 或 Ctrl+C 退出，未知字符明确报错。

模型只使用末尾 block_size 个字符，窗口内位置从 0 开始，每次重新计算，无 KV Cache。故事分隔符不参与训练，因此不会自动在故事结束时停止。它是英文续写模型，不具备指令问答能力。

## 练习与检查

已有 01～07 练习原样保留。早期数据练习可能仍引用旧版 dataset 接口；本轮移除了这些接口，旧练习不能保证直接运行，需要学习时按新接口自行调整。正式训练不导入练习。

```powershell
python -B -X utf8 -m unittest discover -s tests -v
```

检查覆盖故事边界与最后标签、短故事、文件错误、紧凑编号、训练更新、非有限值停止、验证模式恢复、scheduler 状态、checkpoint 重载、输出保护及生成行为。CPU 测试仅使用临时小语料。

历史 `training_runs/` 中的莎士比亚实验不代表当前 TinyStories 成绩；保留历史权重用于比较，不删除或覆盖。

## 本次 TinyStories 训练结果

2026-11-20 在 RTX 5060 Laptop GPU 完成 10,000 步，结果目录 `training_runs/tinystories_l4_d256_h4_10k_20261120_175558_988637/`。训练 55,359 篇（12 篇过短不产生 256 字符窗口），验证 1,261 篇（2 篇过短），字符表 103，模型 3,212,288 参数。按要求未检查重复故事。

- 更新前固定验证 loss：4.6557；最佳：0.9922205091（step 9900）；最后一步：0.9931。
- 训练循环总耗时约 495.6 秒（不含前置数据准备），更新函数累计约 438.2 秒。
- 最佳权重重载后在相同 640 个窗口复现 loss 为 0.9922205091；最终 scheduler 与优化器学习率为 1e-5。
- 14 项 CPU 检查、数据/Attention/GPT 演示，以及 GPU 真实 batch 两步和 checkpoint 重载生成检查通过。
- 实际续写仍有搭配、语法和情节错误，不能因 loss 下降就认为故事已经连贯。例如输入 `Once upon a time, there was a little girl named Lily.` 后出现 `They saw the stick was a big dark and wanted to buy honey with the forest.`（seed 42、temperature 0.7、top-k 20）。

体验这次权重：

```powershell
python -X utf8 generate.py --checkpoint training_runs/tinystories_l4_d256_h4_10k_20261120_175558_988637/best.pt --temperature 0.7
```


## 第二轮实验流程

`experiments/run_round_two.py` 固定执行完整 GPU 两步显存预检、30,000 步正式训练、最佳权重重载验证，以及全部新旧模型续写对比。CPU 回归检查应先单独运行。直接启动此脚本会执行长训，不是只做检查。

```powershell
python -B -u -X utf8 experiments/run_round_two.py
```

正式训练每 20 步记录区间平均 loss，每 500 步及最后一步验证，step 0 也验证。数据、字符编码、位置编码和 FP32 保持不变；不加 warmup、BPE、AMP 或 KV Cache，不检查重复故事。窗口变长会跳过更多短故事，实际数量写入配置及终端。

本轮是容量、上下文和训练预算同时变化的效果实验。新旧验证 loss 对应不同长度与窗口位置，不作为严格同条件比较。固定生成对比使用三个指定开头、种子 42/123、长度 150/500、temperature 0.7 和 top-k 20，总计 24 条输出；所有原样文本保存为 samples.json 和 samples.md。verification.json 记录显存峰值、最佳/最后 loss、重载复现及耗时。生成脚本的默认 checkpoint 不随实验自动改变。


## 第二轮已完成：2026-11-23

结果目录 `training_runs/tinystories_l6_d384_h6_30k_20261123_152613_019931/`。完整 6×384、6 头、512 字符模型，batch size 16，10,726,656 参数，30,000 步，无显存回退。16 项 CPU 回归与完整 GPU 预检通过。

- 训练循环约 5,081.4 秒（84 分 41 秒）；峰值分配显存约 2.668GiB、峰值预留约 2.863GiB。
- 最佳与最后权重均在 step 30,000，验证 loss 0.6727846801，重载后精确复现。最终学习率 1e-5，数据哈希一致。
- samples.md / samples.json 保存全部 24 条固定新旧输出，REPORT.md 逐对记录全部观察，verification.json 保存验收数值。
- 局部句式比旧模型更完整，但 500 字符续写仍存在人物代词混乱、语法错误和情节跳转，尚不能认为故事已经稳定连贯。两轮 loss 的评估上下文和窗口不同，不是严格同条件比较。

```powershell
python -X utf8 generate.py --checkpoint training_runs/tinystories_l6_d384_h6_30k_20261123_152613_019931/best.pt --temperature 0.7
```
