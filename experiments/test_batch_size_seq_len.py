from pathlib import Path
import sys
from time import perf_counter

import torch

# Allow direct execution of this script from outside the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import GPT
from train import train_step
import argparse
import json
device=torch.device("cuda:0")
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False


parser=argparse.ArgumentParser()
parser.add_argument("--batch-size",type=int,default=16)
parser.add_argument("--seq-length",type=int,default=512)
args=parser.parse_args()
B,T,V=args.batch_size,args.seq_length,103
warmup,steps=5,20
model=GPT(vocab_size=V,n_embd=384,num_heads=6,n_layer=6,block_size=512,dropout=0.1).to(device)
optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0.01)

tokens=torch.randint(V,(B,T+1),device=device)
batch=(tokens[:,:-1].contiguous(),tokens[:,1:].contiguous())

for _ in range(warmup):
    train_step(model,optimizer,batch,device)

torch.cuda.synchronize(device)
torch.cuda.reset_peak_memory_stats(device)
start=perf_counter()

for _ in range(steps):
    train_step(model,optimizer,batch,device)

torch.cuda.synchronize(device)
elapsed=perf_counter()-start

print(json.dumps({
    "batch_size": B,
    "seq_length": T,
    "ms_per_step": elapsed * 1000 / steps,
    "tokens_per_sec": B * T * steps / elapsed,
    "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
}))