import os
import json
import numpy as np
import soundfile as sf
from tqdm import tqdm
import torch
import librosa
import logging
import hashlib
from functools import lru_cache

# 屏蔽 transformers 的 INFO 级别日志
logging.getLogger("transformers").setLevel(logging.WARNING)

from transformers import (
    WhisperProcessor, 
    WhisperForConditionalGeneration,
    AutoProcessor as QwenAudioProcessor,
    Qwen2AudioForConditionalGeneration,
)


# -------------------------- 1. 配置参数 (请根据环境修改) --------------------------
# --- 输入路径 ---
CLEAN_JSONL_PATH = "/mnt/data1/chendazhong/Whisper_MCE/converted_data_with_topic.jsonl"  # 带topic的数据集
NOISE_DIR = "/mnt/data1/chendazhong/Whisper_MCE/DEMAND"  # DEMAND噪音根目录
# --- 输出路径 ---
BASE_OUTPUT_DIR = "/mnt/data1/chendazhong/Whisper_MCE/noisy_experiment_scene_matched"
# --- 模型标识符 ---
WHISPER_MODEL_PATH = "cantonese_models/whisper-tiny-finetune"  # ASR1: 微调Whisper
QWEN_AUDIO_MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"  # ASR2: Qwen2-Audio
# --- 处理参数 ---
SNR_LEVELS_DB = [20, 10, 5, 0, -5, -10]  # 信噪比等级
TARGET_SR = 16000  # 目标采样率（与DEMAND的16k匹配）
# --- 设备配置 ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QWEN_TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
WHISPER_TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

# 可选：限制 CPU 线程，避免与 librosa 等库争用，按需开启
try:
    torch.set_num_threads(max(1, os.cpu_count() // 2))
except Exception:
    pass

# -------------------------- 2. 核心映射：Topic→DEMAND场景 --------------------------
TOPIC_TO_SCENES = {
    "天氣": ["DLIVING", "STRAFFIC", "TBUS"],
    "工作": ["OOFFICE", "OMEETING", "OHALLWAY"],
    "體育": ["NFIELD", "SPSQUARE"],
    "學習": ["OOFFICE", "PRESTO"],
    "食物": ["DKITCHEN", "PCAFETER", "SCAFE"],
    "本地時事": ["OHALLWAY", "SCAFE", "PSTATION"],
    "旅遊": ["TMETRO", "TBUS", "NPARK", "SPSQUARE"],
    "購物": ["SPSQUARE", "PRESTO"],
    "娛樂": ["PCAFETER", "SCAFE", "DLIVING"],
    "健康同健身": ["DLIVING", "NFIELD"],
    "社交媒体同网络文化": ["DLIVING", "OOFFICE"],
    "宠物": ["DLIVING", "NPARK"],
    "爱好同兴趣": ["OHALLWAY", "SCAFE"],
    "科技同新闻": ["OOFFICE", "OMEETING"],
    "环境": ["NRIVER", "NPARK"],
    "电影同电视剧": ["DLIVING"],
    "音乐同艺术": ["DLIVING", "PRESTO"],
    "历史同文学": ["PRESTO", "DLIVING"]
}

# -------------------------- 3. 工具函数 --------------------------
def stable_uid(s: str) -> str:
    """给定字符串生成稳定短UID（8位）"""
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:8]

@lru_cache(maxsize=128)
def load_audio_resample_cached(file_path: str):
    """带缓存的音频加载与重采样（用于噪声文件），避免重复IO"""
    try:
        audio, _ = librosa.load(file_path, sr=TARGET_SR, mono=True)
        return audio
    except Exception as e:
        print(f"\n[警告] 加载音频失败，跳过: {file_path}. 错误: {e}")
        return None

def load_audio_resample(file_path):
    """加载音频并 resample 到目标采样率（用于干净语音，不缓存以省内存）"""
    try:
        audio, _ = librosa.load(file_path, sr=TARGET_SR, mono=True)
        return audio
    except Exception as e:
        print(f"\n[警告] 加载音频失败，跳过: {file_path}. 错误: {e}")
        return None

def add_noise(clean_audio, noise_audio, snr_db):
    """将噪音以指定SNR混入干净音频"""
    if len(noise_audio) < len(clean_audio):
        repeats = int(np.ceil(len(clean_audio) / len(noise_audio)))
        noise_audio = np.tile(noise_audio, repeats)[:len(clean_audio)]
    else:
        start = np.random.randint(0, len(noise_audio) - len(clean_audio) + 1)
        noise_audio = noise_audio[start:start + len(clean_audio)]
    
    clean_power = np.mean(clean_audio ** 2)
    noise_power = np.mean(noise_audio ** 2)
    if clean_power == 0: return noise_audio
    if noise_power == 0: return clean_audio
    scale = np.sqrt(clean_power / (noise_power * 10 ** (snr_db / 10)))
    noisy_audio = clean_audio + noise_audio * scale
    
    max_val = np.max(np.abs(noisy_audio))
    if max_val > 1.0:
        noisy_audio = noisy_audio / max_val
    return noisy_audio

def calculate_cer(reference: str, hypothesis: str) -> float:
    """计算字符错误率（CER）"""
    if not reference and not hypothesis: return 0.0
    if not reference: return 1.0
    if not hypothesis: return 1.0
    ref_len, hyp_len = len(reference), len(hypothesis)
    distance = np.zeros((ref_len + 1, hyp_len + 1), dtype=int)
    for i in range(ref_len + 1): distance[i][0] = i
    for j in range(hyp_len + 1): distance[0][j] = j
    for i in range(1, ref_len + 1):
        ri = reference[i-1]
        for j in range(1, hyp_len + 1):
            cost = 0 if ri == hypothesis[j-1] else 1
            a = distance[i-1][j] + 1
            b = distance[i][j-1] + 1
            c = distance[i-1][j-1] + cost
            distance[i][j] = a if a <= b and a <= c else (b if b <= c else c)
    return distance[ref_len][hyp_len] / ref_len

# -------------------------- 4. 模型加载与推理 --------------------------
def load_models():
    """加载Whisper和Qwen2-Audio模型"""
    print("正在加载ASR模型...")
    whisper_processor = WhisperProcessor.from_pretrained(WHISPER_MODEL_PATH)
    whisper_model = WhisperForConditionalGeneration.from_pretrained(
        WHISPER_MODEL_PATH, torch_dtype=WHISPER_TORCH_DTYPE
    ).to(DEVICE)
    whisper_model.eval()

    qwen_processor = QwenAudioProcessor.from_pretrained(QWEN_AUDIO_MODEL_PATH, trust_remote_code=True)
    qwen_model = Qwen2AudioForConditionalGeneration.from_pretrained(
        QWEN_AUDIO_MODEL_PATH, torch_dtype=QWEN_TORCH_DTYPE,
        device_map="auto", trust_remote_code=True
    )
    qwen_model.eval()
    print("所有模型加载完毕。")
    return {"whisper": (whisper_model, whisper_processor), "qwen": (qwen_model, qwen_processor)}

@torch.inference_mode()
def run_whisper_inference(model, processor, audio_input):
    """Whisper模型推理（ASR1）"""
    inputs = processor(audio_input, sampling_rate=TARGET_SR, return_tensors="pt")
    input_features = inputs.input_features.to(DEVICE).to(WHISPER_TORCH_DTYPE)
    predicted_ids = model.generate(input_features, task="transcribe")
    asr_result = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return asr_result.strip()

@torch.inference_mode()
def run_qwen_inference(model, processor, audio_input):
    """Qwen2-Audio模型推理（ASR2）"""
    text_instruction = """
请转录以下粤语音频，严格遵循以下规则：
1. 完整保留粤语口语化表达（如“咁”“啲”“佢”等特色词汇），不替换为普通话词汇；
2. 音频中出现的英文单词、短语或缩写直接保留原文，不翻译为中文；
3. 按音频实际内容转录，不修正发音或语法“错误”（如口误、重复）；
4. 不添加任何标点符号、解释说明或额外内容，仅输出转录文本；
5. 若音频内容无法识别，直接输出“[无法识别]”。
"""
    conversation = [{"role": "user", "content": [
        {"type": "audio", "audio": audio_input, "sampling_rate": TARGET_SR},
        {"type": "text", "text": text_instruction}
    ]}]
    
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    model_inputs = processor(text=text, audios=audio_input, return_tensors="pt").to(model.device)
    generated_ids = model.generate(**model_inputs, do_sample=False, max_new_tokens=512)
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    for prefix in [
        "好的，根据提供的所有信息，最准确的识别结果是：", 
        "好的，这段粤语音频的转录结果是：",
        "音频的转录结果如下：", "转录结果是："
    ]:
        if response.startswith(prefix):
            response = response[len(prefix):]
            break
    response = response.strip().strip('\"\'`')
    return response if response else "[无法识别]"

# -------------------------- 5. 主处理流程（断点续跑 + 确定性采样 + 缓存IO） --------------------------
def main():
    # 预处理：建立DEMAND场景→噪音文件路径的映射
    scene_to_noise_files = {}
    for scene in os.listdir(NOISE_DIR):
        scene_path = os.path.join(NOISE_DIR, scene)
        if not os.path.isdir(scene_path):
            continue
        noise_files = [
            os.path.join(scene_path, f) 
            for f in os.listdir(scene_path) 
            if f.endswith(".wav") and os.path.isfile(os.path.join(scene_path, f))
        ]
        if noise_files:
            scene_to_noise_files[scene] = sorted(noise_files)  # 排序以保证确定性
            print(f"加载场景 {scene} 的噪音文件 {len(noise_files)} 个")
        else:
            print(f"警告：场景 {scene} 下未找到wav文件，将跳过该场景")
    
    # 创建输出目录
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)
    models = load_models()
    
    # 加载带topic的干净数据
    print(f"从 {CLEAN_JSONL_PATH} 加载带topic的原始数据...")
    clean_records = []
    with open(CLEAN_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line.strip())
                if ("audio" in record and "path" in record["audio"] 
                    and "sentence" in record and "topic" in record):
                    audio_path = record["audio"]["path"]
                    if os.path.exists(audio_path):
                        clean_records.append(record)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"警告：跳过格式错误的行: {line.strip()} - {e}")
    print(f"共加载 {len(clean_records)} 条有效带topic的记录。")
    
    # 按SNR级别处理
    for snr_db in SNR_LEVELS_DB:
        print(f"\n{'='*20} 开始处理 SNR = {snr_db} dB {'='*20}")
        output_audio_dir = os.path.join(BASE_OUTPUT_DIR, f"noisy_audio_snr_{snr_db}")
        os.makedirs(output_audio_dir, exist_ok=True)
        output_jsonl_path = os.path.join(BASE_OUTPUT_DIR, f"results_snr_{snr_db}.jsonl")

        # 读取已完成集合（支持断点续跑）
        done_keys = set()
        if os.path.exists(output_jsonl_path):
            with open(output_jsonl_path, "r", encoding="utf-8") as fin:
                for line in fin:
                    try:
                        r = json.loads(line.strip())
                        key = (r.get("OriginalAudioPath"), r.get("SNR_dB"))
                        if key[0] is not None:
                            done_keys.add(key)
                    except Exception:
                        continue
            print(f"[断点续跑] 已检测到 {len(done_keys)} 条完成记录，将跳过。")

        # 以“追加”方式写结果，避免覆盖
        with open(output_jsonl_path, "a", encoding="utf-8") as f_out:
            progress_bar = tqdm(enumerate(clean_records), total=len(clean_records), desc=f"SNR={snr_db}dB", dynamic_ncols=True)
            for i, clean_record in progress_bar:
                original_audio_path = None
                try:
                    original_audio_path = clean_record["audio"]["path"]
                    ground_truth = clean_record["sentence"]
                    topic = clean_record["topic"]

                    # 已完成则跳过
                    if (original_audio_path, snr_db) in done_keys:
                        continue

                    # topic 映射校验
                    if topic not in TOPIC_TO_SCENES:
                        # 不在映射，直接标为完成（写入一条说明记录可选）
                        # continue 也可；这里选择跳过并不写结果
                        continue

                    # 生成确定性随机源（保证复现 & 便于跳过逻辑预测输出文件名）
                    seed_src = f"{original_audio_path}|{snr_db}"
                    seed_int = int(hashlib.sha1(seed_src.encode("utf-8")).hexdigest(), 16) & 0x7FFFFFFF
                    # Python 的 np.random 不同进程/线程安全；本处仅用于索引选择
                    # 直接通过模运算实现“确定性选择”
                    candidate_scenes = [s for s in TOPIC_TO_SCENES[topic] if s in scene_to_noise_files]
                    if not candidate_scenes:
                        continue
                    scene_idx = seed_int % len(candidate_scenes)
                    selected_scene = candidate_scenes[scene_idx]
                    noise_files = scene_to_noise_files[selected_scene]
                    noise_idx = (seed_int // 9973) % len(noise_files)  # 不同质数扰动
                    noise_path = noise_files[noise_idx]

                    # 构造稳定输出文件名（包含路径哈希，避免“i”导致的不稳定）
                    clean_basename = os.path.splitext(os.path.basename(original_audio_path))[0]
                    uid = stable_uid(original_audio_path)
                    noisy_filename = f"{clean_basename}_{uid}_snr{snr_db}_scene_{selected_scene}.wav"
                    noisy_audio_path = os.path.join(output_audio_dir, noisy_filename)

                    # 如果输出音频已存在，也视为已完成，直接登记于 done_keys 并跳过推理（进一步加速）
                    if os.path.exists(noisy_audio_path):
                        done_keys.add((original_audio_path, snr_db))
                        # 如果想保证 jsonl 一定有记录，可在此读取现有 jsonl 判断是否已有行；为了速度，这里仅跳过
                        continue

                    # 加载干净音频
                    clean_audio = load_audio_resample(original_audio_path)
                    if clean_audio is None:
                        continue

                    # 加载噪声（带缓存，显著减少重复IO）
                    noise_audio = load_audio_resample_cached(noise_path)
                    if noise_audio is None:
                        continue

                    # 注入噪声
                    noisy_audio = add_noise(clean_audio, noise_audio, snr_db)

                    # 保存带噪音频
                    sf.write(noisy_audio_path, noisy_audio, TARGET_SR)

                    # 模型推理
                    asr1_text = run_whisper_inference(models["whisper"][0], models["whisper"][1], noisy_audio)
                    asr2_text = run_qwen_inference(models["qwen"][0], models["qwen"][1], noisy_audio)

                    # 计算CER
                    cer1 = calculate_cer(ground_truth, asr1_text)
                    cer2 = calculate_cer(ground_truth, asr2_text)

                    # 保存结果
                    output_record = {
                        "Text": ground_truth, 
                        "Topic": topic,
                        "Scene": selected_scene,
                        "NoisyAudioPath": noisy_audio_path,
                        "OriginalAudioPath": original_audio_path, 
                        "NoisePath": noise_path,
                        "SNR_dB": snr_db,
                        "ASR1": asr1_text, 
                        "CER1": round(cer1, 4),
                        "ASR2": asr2_text, 
                        "CER2": round(cer2, 4)
                    }
                    f_out.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                    f_out.flush()  # 及时落盘，便于中断后继续
                    done_keys.add((original_audio_path, snr_db))

                except Exception as e:
                    path_info = f"({original_audio_path})" if original_audio_path else ""
                    print(f"\n处理记录 {i} {path_info} 时出错: {e}，跳过")
        
        print(f"SNR = {snr_db} dB 处理完成。")
        print(f"带噪音频保存至: {output_audio_dir}")
        print(f"结果JSONL保存至: {output_jsonl_path}")
    
    print("\n所有任务处理完成！")

if __name__ == "__main__":
    main()
