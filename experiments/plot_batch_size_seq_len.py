import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results_dir = root / "benchmark_results" / "batch_size_seq_len"
source = results_dir / "batch_benchmark_20261203_161443.csv"

with source.open(encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

lengths = [256, 512]
width = 0.35
fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")

for ax, metric, ylabel in zip(
    axes,
    ["peak_allocated_gib", "ms_per_step"],
    ["Peak allocated memory (GiB)", "Step time (ms/step)"],
):
    for batch_size, offset in [(8, -width / 2), (16, width / 2)]:
        values = [
            median(
                float(row[metric]) for row in rows
                if int(row["batch_size"]) == batch_size
                and int(row["seq_length"]) == length
            )
            for length in lengths
        ]
        ax.bar([i + offset for i in range(len(lengths))], values,
               width=width, label=f"Batch size {batch_size}")

    ax.set_xticks(range(len(lengths)), lengths)
    ax.set_xlabel("Sequence length (characters)")
    ax.set_ylabel(ylabel)
    ax.legend()

fig.savefig(results_dir / "batch_benchmark.png", dpi=200)
plt.show()