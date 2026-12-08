import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "benchmark_results" / "kvcache_decode"
    sources = [
        results_dir / "decode_scan_decode=32_1.csv",
        results_dir / "decode_scan_decode=32.csv",
    ]

    samples = defaultdict(list)
    for source in sources:
        with source.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                prefix_len = int(row["prefix_len"])
                samples[prefix_len].append((
                    float(row["no_cache_ms_per_step"]),
                    float(row["cached_ms_per_step"]),
                ))

    lengths = sorted(samples)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")

    for column, label, color, offset in [
        (0, "No KV cache", "tab:blue", -2),
        (1, "With KV cache", "tab:orange", 2),
    ]:
        medians = []
        for length in lengths:
            values = [pair[column] for pair in samples[length]]
            # 只把散点左右错开一点，避免两条路径的点完全重叠。
            ax.scatter(
                [length + offset] * len(values), values,
                color=color, alpha=0.25, s=22, edgecolors="none",
            )
            medians.append(median(values))

        ax.plot(lengths, medians, "o-", color=color, linewidth=2, label=label)

    ax.set(
        title="KV Cache: Decode Latency vs. Prefix Length",
        xlabel="Prefix length (characters)",
        ylabel="Decode latency (ms/step)",
        xticks=lengths,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    output = results_dir / "decode_prefix_length.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"图已保存：{output}")


if __name__ == "__main__":
    main()