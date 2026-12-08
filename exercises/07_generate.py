"""练习 7：复用权重加载与终端框架，自己写采样和逐字符生成。"""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import encode_prompt, main, validate_sampling


def sample_next_token(logits, temperature=0.8, top_k=20, generator=None):
    validate_sampling(1, temperature, top_k)
    # TODO 1：检查 logits 有限；temperature=0 时直接选 argmax，返回 [B,1]。
    if temperature == 0:
        return logits.argmax(dim=-1,keepdim=True)
    # TODO 2：除以 temperature，检查结果有限；top_k>0 时保留最高 k 项。
    scaled=logits/temperature
    
    values,indices=torch.topk(scaled,top_k,dim=-1)
    probalilities=torch.softmax(values,dim=-1)
    selected=torch.multinomial(probalilities,num_samples=1,generator=generator)
    # TODO 3：softmax + multinomial，传入 generator；top-k 结果需映射回词表编号。
    return indices.gather(-1,selected)


@torch.inference_mode()
def generate_text(model, tokenizer, prompt, max_new_tokens=200,
                  temperature=0.8, top_k=20, generator=None):
    validate_sampling(max_new_tokens, temperature, top_k)
    prompt_ids = encode_prompt(tokenizer, prompt)
    # TODO 4：切换 eval，在模型设备上建立形状 [1,T] 的 long 输入，记录原长度。
    model.eval()
    device=next(model.parameters()).device
    context=torch.tensor([prompt_ids],dtype=torch.long,device=device)
    prefix=context.size(1)
    # TODO 5：每轮只取最后 block_size 个编号前向计算，取得最后位置 logits。
    for _ in range(max_new_tokens):
        inputs=context[:,-model.block_size:]
        logits=model(inputs)
        torch.concat([context,sample_next_token(logits[:,-1,:],temperature,top_k,generator)],dim=1)
    # TODO 6：调用本练习 sample_next_token，追加一个编号，重复 max_new_tokens 次。
    # TODO 7：只解码新增编号并返回字符串；不返回 prompt 或起始换行。
    return (tokenizer.decode(context[0,prefix:].tolist()))


if __name__ == "__main__":
    # 示例：python exercises/07_generate.py --prompt 'ROMEO:' --max-new-tokens 80
    # main 复用正式加载/显示框架，但生成调用你自己的函数。
    sys.exit(main(generate_fn=generate_text))
