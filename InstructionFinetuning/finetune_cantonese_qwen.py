# -*- coding: utf-8 -*-
import os
import sys
import json
import numpy as np
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from datasets import load_from_disk
from transformers import (
    AutoProcessor, Qwen2AudioForConditionalGeneration,
    TrainingArguments, Trainer
)
from peft import LoraConfig, get_peft_model

# =============== 基本配置 ===============
MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
OUTPUT_DIR = "cantonese_sift_model_audio"

# 把这两个目录改成你上次 map 后保存的数据集目录（不需要重跑 map）
# 例如：os.path.join(OUTPUT_DIR, "train_arrow") / os.path.join(OUTPUT_DIR, "dev_arrow")
TRAIN_ARROW_DIR = os.path.join(OUTPUT_DIR, "train_arrow")
DEV_ARROW_DIR   = os.path.join(OUTPUT_DIR, "dev_arrow")

# 训练超参
BATCH_SIZE = 2
LEARNING_RATE = 2e-4
EPOCHS = 2
GRADIENT_ACCUMULATION_STEPS = 4
USE_BF16 = False  # A100/H100 可 True 并把 fp16=False

# =============== 检查已缓存数据 ===============
if not os.path.isdir(TRAIN_ARROW_DIR) or not os.path.isdir(DEV_ARROW_DIR):
    print(f"[ERROR] 未找到缓存数据集目录：\n"
          f"  TRAIN_ARROW_DIR = {TRAIN_ARROW_DIR}\n"
          f"  DEV_ARROW_DIR   = {DEV_ARROW_DIR}\n"
          f"请指向你上次 map 后保存的目录（tokenized_train.save_to_disk(...) / tokenized_dev.save_to_disk(...)）。\n"
          f"如果还未保存过，请先运行保存 map 的脚本再来恢复训练。")
    sys.exit(1)

print(">> 正在从磁盘加载预处理后的数据集（不重跑 map）...")
tokenized_train = load_from_disk(TRAIN_ARROW_DIR)
tokenized_dev   = load_from_disk(DEV_ARROW_DIR)
print("Loaded sizes:", len(tokenized_train), len(tokenized_dev))

# =============== 过滤极少数坏样本（不重算，仅扫描缓存） ===============
def _has_audio_values(ex):
    av = ex.get("audio_values", None)
    if av is None:
        return False
    if isinstance(av, (list, tuple)):
        return len(av) > 0
    if isinstance(av, np.ndarray):
        return av.size > 0
    # 保险处理：其它非空类型认为有效
    return True

print(">> 快速过滤缺失/空 audio_values 的样本（不重算）...")
tokenized_train = tokenized_train.filter(_has_audio_values, num_proc=1)
tokenized_dev   = tokenized_dev.filter(_has_audio_values, num_proc=1)
print("After filter sizes:", len(tokenized_train), len(tokenized_dev))

if len(tokenized_train) == 0:
    print("[ERROR] 过滤后训练集为空。请确认你的缓存数据集中包含字段 'audio_values'，或回到生成阶段检查。")
    sys.exit(1)

# =============== 加载处理器与模型 ===============
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer  = processor.tokenizer
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

print(">> 加载基础模型与 LoRA 适配器...")
model = Qwen2AudioForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16 if USE_BF16 else torch.float16,
    device_map="auto",
    trust_remote_code=True
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 尝试绑定权重（有些版本会有提示，不影响训练）
if hasattr(model, "tie_weights"):
    try:
        model.tie_weights()
    except Exception:
        pass

# =============== Collator：文本按最长补齐；audio_values 原样传入 ===============
@dataclass
class DataCollatorForQwenAudioSFT:
    tokenizer: Any
    label_pad_token_id: int = -100
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 安全断言：确保每个样本都带 audio_values
        audio_list = []
        input_ids, labels, attn = [], [], []

        for i, f in enumerate(features):
            # 断言 audio_values
            av = f.get("audio_values", None)
            if av is None:
                raise ValueError(f"batch 内样本 {i} 缺少 audio_values")
            if isinstance(av, (list, tuple)):
                if len(av) == 0:
                    raise ValueError(f"batch 内样本 {i} audio_values 为空")
            elif isinstance(av, np.ndarray):
                if av.size == 0:
                    raise ValueError(f"batch 内样本 {i} audio_values 为空 (numpy)")
            audio_list.append(av)

            input_ids.append(torch.tensor(f["input_ids"], dtype=torch.long))
            labels.append(torch.tensor(f["labels"], dtype=torch.long))
            attn.append(torch.tensor(f["attention_mask"], dtype=torch.long))

        # 动态 pad（按 batch 内最长）
        max_len = max(x.size(0) for x in input_ids)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        pad_id = self.tokenizer.pad_token_id
        def _pad(seq, pad_value):
            pad_len = max_len - seq.size(0)
            return torch.nn.functional.pad(seq, (0, pad_len), value=pad_value) if pad_len > 0 else seq

        input_ids = torch.stack([_pad(x, pad_id) for x in input_ids], dim=0)
        labels    = torch.stack([_pad(x, self.label_pad_token_id) for x in labels], dim=0)
        attn      = torch.stack([_pad(x, 0) for x in attn], dim=0)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attn,
            "audio_values": audio_list,
        }

data_collator = DataCollatorForQwenAudioSFT(tokenizer=tokenizer)

# =============== 训练参数（使用新参数名 eval_strategy） ===============
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    warmup_steps=500,
    eval_strategy="epoch",      # 替代 evaluation_strategy（已弃用）
    save_strategy="epoch",
    logging_dir=f"{OUTPUT_DIR}/logs",
    fp16=not USE_BF16,
    bf16=USE_BF16,
    report_to="none",
)

# =============== Trainer & Train ===============
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_dev,
    data_collator=data_collator
)

print(">> 开始恢复训练（不重跑 map）...")
trainer.train()

# =============== 保存 ===============
print(">> 保存最终模型与分词器...")
model.save_pretrained(f"{OUTPUT_DIR}/final")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")
print(f"✅ 训练完成，模型已保存到：{OUTPUT_DIR}/final")
