import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent
benchmark = script_dir / "test_batch_size_seq_len.py"

configs={
    'A':(8,256),
    'B':(8,512),
    'C':(16,256),
    'D':(16,512)
}
orders=['ABCD','DCBA','BDAC']

timestamp=datetime.now().strftime('%Y%m%d_%H%M%S')
output_dir = project_dir / "benchmark_results" / "batch_size_seq_len"
output_dir.mkdir(parents=True, exist_ok=True)
output = output_dir / f"batch_benchmark_{timestamp}.csv"
fields = [
    "group", "round", "batch_size", "seq_length",
    "ms_per_step", "tokens_per_sec", "peak_allocated_gib",
]

with output.open("x", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    for round_no,order in enumerate(orders,start=1):
        for group in order:
            batch_size,seq_len=configs[group]
            print(f"第 {round_no} 轮 | {group} | B={batch_size}, T={seq_len}",
                  flush=True)
            result=subprocess.run(
                args=[
                    sys.executable,str(benchmark),
                    '--batch-size',str(batch_size),
                    '--seq-length',str(seq_len)
                ],
                check=True,
                text=True,
                cwd=project_dir,
                stdout=subprocess.PIPE
            )
            metrices=json.loads(result.stdout)
            writer.writerow({'group':group,'round':round_no,**metrices})
            file.flush()
            print(f"  {metrices['ms_per_step']:.2f} ms/step, "
                  f"{metrices['peak_allocated_gib']:.3f} GiB", flush=True)
print("完成：共 12 条原始测量记录。")