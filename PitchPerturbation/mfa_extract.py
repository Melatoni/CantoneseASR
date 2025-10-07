import os
import json
import re
import pycantonese

# 配置路径
INPUT_JSONL = "/mnt/data1/chendazhong/Whisper_MCE/MCE_ASR2_results_new_2.jsonl"
LAB_DIR = "/mnt/data1/chendazhong/Whisper_MCE/lab_files"  # 存放.lab文件
os.makedirs(LAB_DIR, exist_ok=True)

# 读取JSONL数据
with open(INPUT_JSONL, "r", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f]

# 生成.lab文件（每个音频对应一个拼音标注）
for sample in samples:
    audio_basename = os.path.splitext(os.path.basename(sample["AudioPath"]))[0]
    lab_path = os.path.join(LAB_DIR, f"{audio_basename}.lab")
    
    # 提取纯粤语汉字（过滤英文、标点）
    text = sample["Text"]
    chars = [c for c in text if c.strip() and c.isalpha() and not c.encode('utf-8').isalpha()]
    
    # 转换为Jyutping拼音（带声调）
    jyutping_list = []
    for char in chars:
        try:
            # 单个字符转拼音（取第一个发音）
            jyutping = pycantonese.characters_to_jyutping([char])[0][0]
            jyutping_list.append(jyutping)
        except:
            continue  # 跳过无法识别的字符
    
    # 写入.lab文件（空格分隔拼音）
    with open(lab_path, "w", encoding="utf-8") as f:
        f.write(' '.join(jyutping_list))
    print(f"生成标注：{lab_path}")