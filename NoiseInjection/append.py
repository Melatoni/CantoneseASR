# ==============================================================================
#           为指定结果文件追加 Whisper-Tiny Baseline (ASR3/CER3)
#           并跳过已处理好的记录
# ==============================================================================
import os
import json
import numpy as np
from tqdm import tqdm
import torch
import librosa
import re
import logging

# 屏蔽 transformers 的 INFO 级别日志
logging.getLogger("transformers").setLevel(logging.WARNING)

from transformers import WhisperProcessor, WhisperForConditionalGeneration

# -------------------------- 1. 配置参数 (请根据您的环境修改) --------------------------
# --- 输入/输出路径 ---
EXISTING_RESULTS_DIR = "/mnt/data1/chendazhong/Whisper_MCE/noisy_experiment_final"
OUTPUT_DIR = "/mnt/data1/chendazhong/Whisper_MCE/noisy_experiment_final_with_baseline"

# --- 模型标识符 ---
WHISPER_BASELINE_PATH = "/mnt/data1/chendazhong/models/whisper-tiny"  # 基线模型

# --- 处理参数 ---
TARGET_SR = 16000

# --- 设备配置 ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WHISPER_TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

# --- 指定需要处理的文件列表 ---
TARGET_FILES = [
    "results_snr_clean_jiwer.jsonl"
]

# -------------------------- 2. 核心功能函数 --------------------------
def load_audio_resample(file_path):
    """加载并重采样音频"""
    try:
        audio, _ = librosa.load(file_path, sr=TARGET_SR, mono=True)
        return audio
    except Exception as e:
        print(f"\n[警告] 加载音频失败，将跳过: {file_path}. 错误: {e}")
        return None

def normalize_text(text: str) -> str:
    """文本正则化函数，用于公平计算CER"""
    if not isinstance(text, str): return ""
    text = text.lower()
    # 移除非字母、数字、中文字符和空格的所有内容
    text = re.sub(r'[^\w\s\u4e00-\u9fa5]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def calculate_cer(reference: str, hypothesis: str) -> float:
    """计算字符错误率 (CER)"""
    if not reference and not hypothesis: return 0.0
    if not reference: return 1.0 # 如果参考为空，则错误率为100%
    if not hypothesis: return 1.0 # 如果假设为空，则错误率为100%
    
    ref_len = len(reference)
    # 使用 Wagner-Fischer 算法计算编辑距离
    distance = np.zeros((ref_len + 1, len(hypothesis) + 1), dtype=int)
    for i in range(ref_len + 1):
        distance[i][0] = i
    for j in range(len(hypothesis) + 1):
        distance[0][j] = j
    for i in range(1, ref_len + 1):
        for j in range(1, len(hypothesis) + 1):
            cost = 0 if reference[i-1] == hypothesis[j-1] else 1
            distance[i][j] = min(distance[i-1][j] + 1,      # Deletion
                                 distance[i][j-1] + 1,      # Insertion
                                 distance[i-1][j-1] + cost) # Substitution
    return distance[ref_len][len(hypothesis)] / ref_len

def run_whisper_inference(model, processor, audio_input, language="cantonese", task="transcribe"):
    """通用的Whisper推理函数"""
    inputs = processor(audio_input, sampling_rate=TARGET_SR, return_tensors="pt")
    input_features = inputs.input_features.to(DEVICE).to(WHISPER_TORCH_DTYPE)
    
    with torch.no_grad():
        predicted_ids = model.generate(input_features, language=language, task=task)
        
    asr_result = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return asr_result.strip()

# -------------------------- 3. 主处理流程 --------------------------
def main():
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 加载基线模型
    print(f"正在加载基线Whisper模型: {WHISPER_BASELINE_PATH}")
    processor = WhisperProcessor.from_pretrained(WHISPER_BASELINE_PATH)
    model = WhisperForConditionalGeneration.from_pretrained(
        WHISPER_BASELINE_PATH, torch_dtype=WHISPER_TORCH_DTYPE
    ).to(DEVICE)
    model.eval()
    print("模型加载完毕。")

    # 筛选存在的目标文件
    existing_files = []
    for filename in TARGET_FILES:
        file_path = os.path.join(EXISTING_RESULTS_DIR, filename)
        if os.path.exists(file_path):
            existing_files.append(filename)
        else:
            print(f"[警告] 目标文件不存在，将跳过: {filename}")

    if not existing_files:
        print(f"[错误] 在目录 {EXISTING_RESULTS_DIR} 中未找到任何指定的文件。")
        return

    print(f"找到 {len(existing_files)} 个待处理的结果文件。")

    # 遍历每个指定的jsonl文件
    for filename in existing_files:
        input_path = os.path.join(EXISTING_RESULTS_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)
        
        print(f"\n{'='*20} 正在处理文件: {filename} {'='*20}")

        records_to_process = []
        with open(input_path, "r", encoding="utf-8") as f_in:
            for line in f_in:
                records_to_process.append(json.loads(line.strip()))
        
        # 统计需要处理和已完成的记录数量
        total = len(records_to_process)
        completed = sum(1 for record in records_to_process if "ASR3_Baseline" in record and "CER3" in record)
        print(f"文件 {filename} 中，共 {total} 条记录，其中 {completed} 条已处理，{total - completed} 条待处理")

        with open(output_path, "w", encoding="utf-8") as f_out:
            progress_bar = tqdm(records_to_process, desc=f"处理 {filename}")
            for record in progress_bar:
                try:
                    # 检查是否已包含完整的处理结果（同时存在ASR3_Baseline和CER3）
                    if "ASR3_Baseline" in record and "CER3" in record:
                        # 已处理完成，直接写入
                        f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        continue

                    # 从记录中获取必要信息
                    noisy_audio_path = record["OriginalAudioPath"]
                    ground_truth = record.get("Text", "")

                    # 加载带噪音频
                    noisy_audio = load_audio_resample(noisy_audio_path)
                    if noisy_audio is None:
                        # 音频加载失败，写入原始记录
                        f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        continue

                    # 运行基线模型推理
                    asr3_text = run_whisper_inference(model, processor, noisy_audio, language="cantonese")
                    
                    # 计算CER
                    normalized_gt = normalize_text(record.get("TextNormalized", ground_truth))
                    normalized_asr3 = normalize_text(asr3_text)
                    cer3 = calculate_cer(normalized_gt, normalized_asr3)

                    # 更新记录并写入
                    record["ASR3_Baseline"] = asr3_text
                    record["CER3"] = round(cer3, 4)
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                except Exception as e:
                    print(f"\n处理记录 {record.get('OriginalAudioPath', '未知路径')} 时发生错误: {e}。原始记录已写入。")
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
        
        print(f"文件 {filename} 处理完成，结果已保存至: {output_path}")

    print("\n所有指定文件的追加处理任务已完成！")

if __name__ == "__main__":
    main()
