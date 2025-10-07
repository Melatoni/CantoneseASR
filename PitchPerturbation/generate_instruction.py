import os
import json
import torch
from tqdm import tqdm
import logging
from functools import lru_cache

# 屏蔽冗余日志，保持控制台整洁
logging.getLogger("transformers").setLevel(logging.WARNING)

from transformers import (
    AutoProcessor as QwenAudioProcessor,
    Qwen2AudioForConditionalGeneration
)

# -------------------------- 配置参数 (请根据环境修改) --------------------------
# 输入：分类后的元数据（来自preprocess_metadata.py的输出）
CATEGORICAL_JSON = "/mnt/data1/chendazhong/Whisper_MCE/categorical_metadata.json"
# 输出：生成的指令-响应对
OUTPUT_INSTRUCTIONS = "/mnt/data1/chendazhong/Whisper_MCE/cantonese_instruction_data.json"
# Qwen2-Audio模型路径（支持本地路径或Hugging Face Hub路径）
QWEN_AUDIO_MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
# 设备配置
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
# 批量处理参数（根据GPU显存调整，12GB显存建议16-32）
BATCH_SIZE = 32
# 可选：采样比例（如0.1表示使用10%数据，全量设为1.0）
SAMPLE_RATIO = 1.0

# -------------------------- 加载模型 (适配Qwen2-Audio的多模态特性) --------------------------
def load_qwen_audio_model():
    """加载Qwen2-Audio模型，优化初始化效率"""
    print(f"加载Qwen2-Audio模型: {QWEN_AUDIO_MODEL_PATH}")
    processor = QwenAudioProcessor.from_pretrained(
        QWEN_AUDIO_MODEL_PATH,
        trust_remote_code=True  # 必须开启，解析Qwen2-Audio的配置
    )
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        QWEN_AUDIO_MODEL_PATH,
        torch_dtype=TORCH_DTYPE,
        device_map="auto",  # 自动分配设备
        trust_remote_code=True
    ).eval()  # 推理模式
    
    # 预热模型（减少首条推理延迟）
    warmup_prompt = "热身推理"
    inputs = processor(
        text=warmup_prompt,
        return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        model.generate(** inputs, max_new_tokens=10)
    
    print("模型加载完成，设备:", model.device)
    return model, processor

# -------------------------- 生成指令-响应对 (批量优化版) --------------------------
def prepare_batch_prompts(batch_items):
    """批量准备开放式指令的prompt，减少重复计算"""
    prompts = []
    for item in batch_items:
        word = item["word"]
        tone = item["tone"]
        pitch_cat = item["pitch_category"]
        slope_trend = item["slope_trend"]
        speed_cat = item["speed_category"]
        
        # 构造标准化prompt（保留文档3.2节的指令逻辑）
        prompt = f"""请分析「{word}」的语音特征：
        - 声调：{tone}调
        - 音高分类：{pitch_cat}
        - 音高趋势：{slope_trend}
        - 语速：{speed_cat}
        说明这些特征如何体现粤语的发音规律，尤其是{tone}调的典型特点。"""
        prompts.append(prompt)
    return prompts

@lru_cache(maxsize=1024)  # 缓存重复字词的封闭式问答，减少计算
def get_closed_qa(word, tone, pitch_cat, slope_trend, speed_cat):
    """生成封闭式指令-响应对（复用重复内容）"""
    return [
        {"question": f"「{word}」的声调是多少？", 
         "answer": f"「{word}」的声调是{tone}调。"},
        {"question": f"「{word}」的平均音高属于低、中、高哪一类？", 
         "answer": f"「{word}」的平均音高属于{pitch_cat}类。"},
        {"question": f"「{word}」的音高变化趋势是上升、平稳还是下降？", 
         "answer": f"「{word}」的音高变化趋势是{slope_trend}。"},
        {"question": f"「{word}」的语速属于慢、中等还是快？", 
         "answer": f"「{word}」的语速属于{speed_cat}。"}
    ]

def generate_batch_qa(batch_items, model, processor):
    """批量生成指令-响应对，提升GPU利用率"""
    # 1. 准备封闭式问答（直接生成，无需模型调用）
    closed_qa_list = [
        get_closed_qa(
            item["word"], item["tone"], item["pitch_category"],
            item["slope_trend"], item["speed_category"]
        ) for item in batch_items
    ]
    
    # 2. 批量生成开放式问答（模型调用部分）
    open_prompts = prepare_batch_prompts(batch_items)
    
    # 构造Qwen2-Audio的对话格式
    conversations = [
        {"role": "user", "content": [{"type": "text", "text": prompt}]}
        for prompt in open_prompts
    ]
    
    # 转换为模型输入
    texts = [
        processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        for conv in conversations
    ]
    inputs = processor(
        text=texts,
        return_tensors="pt",
        padding=True  # 批量padding
    ).to(model.device)
    
    # 批量生成（移除不支持的参数，解决警告）
    with torch.no_grad():  # 关闭梯度计算
        generated_ids = model.generate(
            **inputs,
            do_sample=False,  # 确定性生成（Qwen2-Audio推荐）
            max_new_tokens=200,  # 控制回答长度
            pad_token_id=processor.tokenizer.pad_token_id  # 显式指定pad token
        )
    
    # 解码并清理回答
    open_answers = processor.batch_decode(generated_ids, skip_special_tokens=True)
    clean_answers = []
    for ans in open_answers:
        # 移除冗余前缀
        for prefix in ["答：", "答案：", "解析：", "好的，", "根据分析，"]:
            ans = ans.removeprefix(prefix).strip()
        clean_answers.append(ans)
    
    # 3. 组合结果
    batch_results = []
    for i in range(len(batch_items)):
        item = batch_items[i]
        batch_results.append({
            "audio": item["audio"],
            "word": item["word"],
            "closed_instructions": closed_qa_list[i],
            "open_instruction": {
                "question": open_prompts[i],
                "answer": clean_answers[i]
            }
        })
    return batch_results

# -------------------------- 主流程 (批量处理优化) --------------------------
def main():
    # 1. 加载分类元数据
    print(f"加载分类元数据: {CATEGORICAL_JSON}")
    with open(CATEGORICAL_JSON, "r", encoding="utf-8") as f:
        categorical_data = json.load(f)
    print(f"原始数据量: {len(categorical_data)} 条")
    
    # 可选：采样部分数据加速处理
    if SAMPLE_RATIO < 1.0:
        import random
        random.seed(42)  # 固定随机种子，保证可复现
        sample_size = int(len(categorical_data) * SAMPLE_RATIO)
        categorical_data = random.sample(categorical_data, sample_size)
        print(f"采样后数据量: {len(categorical_data)} 条 (比例: {SAMPLE_RATIO})")
    
    # 2. 加载Qwen2-Audio模型
    model, processor = load_qwen_audio_model()
    
    # 3. 批量生成指令-响应对
    instructions = []
    total_batches = (len(categorical_data) + BATCH_SIZE - 1) // BATCH_SIZE
    
    for batch_idx in tqdm(range(total_batches), desc="生成指令-响应对"):
        # 提取批次数据
        start = batch_idx * BATCH_SIZE
        end = start + BATCH_SIZE
        batch_items = categorical_data[start:end]
        
        try:
            # 批量生成
            batch_results = generate_batch_qa(batch_items, model, processor)
            instructions.extend(batch_results)
        except Exception as e:
            print(f"处理批次 {batch_idx} 时出错: {e}，跳过该批次")
            continue
        
        # 定期保存中间结果（防止意外中断丢失数据）
        if (batch_idx + 1) % 100 == 0:
            with open(OUTPUT_INSTRUCTIONS, "w", encoding="utf-8") as f:
                json.dump(instructions, f, ensure_ascii=False, indent=2)
            print(f"\n已临时保存 {len(instructions)} 条记录至 {OUTPUT_INSTRUCTIONS}")
    
    # 4. 保存最终结果
    with open(OUTPUT_INSTRUCTIONS, "w", encoding="utf-8") as f:
        json.dump(instructions, f, ensure_ascii=False, indent=2)
    print(f"指令数据集生成完成，共 {len(instructions)} 条记录，保存至 {OUTPUT_INSTRUCTIONS}")

if __name__ == "__main__":
    main()
