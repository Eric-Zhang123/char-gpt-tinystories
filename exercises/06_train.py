"""练习 6：复用正式模型与记录框架，自己完成训练更新和验证。"""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import parse_args, run_training


def train_step(model, optimizer, batch, device, grad_clip=1.0):
    # TODO 1：切换到训练模式，把 inputs、targets 移到 device，并清空旧梯度。
    model.train()
    inputs,targets=(tensor.to(device) for tensor in batch)
    # TODO 2：前向传播，展平 logits/targets 计算交叉熵（不要先 softmax）。
    logits=model(inputs)
    loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1))
    # TODO 3：检查 loss 有限，反向传播，用 clip_grad_norm_ 裁剪并检查梯度。
    loss.backward()
    grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=grad_clip)
    # TODO 4：optimizer.step 更新参数，返回 (loss.item(), grad_norm.item())。
    optimizer.step()
    return loss.item(),grad_norm.item()


@torch.no_grad()
def evaluate(model, loader, device):
    # TODO 5：记录原 training 状态并切换 eval，用 try/finally 保证恢复模式。
    was_training=model.training
    model.eval()
    # TODO 6：遍历验证 batch，计算有限交叉熵，按 token 数累计总损失。
    try:
        token_num=0
        loss_sum=torch.zeros((),device=device)
        for inputs,targets in loader:
            inputs,targets=inputs.to(device),targets.to(device)
            logits=model(inputs)
            loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1))

            loss_sum+=loss.detach()*targets.numel()
            token_num+=targets.numel()
        return loss_sum.item()/token_num

    # TODO 7：返回平均每 token loss；loader 为空时明确报错。
    # 注意：验证没有 backward、梯度裁剪和 optimizer.step。    
    finally:
        model.train(was_training)



if __name__ == "__main__":
    # 首次运行先用 2 步检查，避免默认执行长训：
    # python exercises/06_train.py --max-steps 2 --eval-interval 1 --eval-batches 1
    # 未填 TODO 时会报 NotImplementedError；为保护数据，每次创建独立结果目录。
    run_training(parse_args(), train_step_fn=train_step, evaluate_fn=evaluate)
