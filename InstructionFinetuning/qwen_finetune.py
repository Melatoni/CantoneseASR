import os
import json
import torch
import numpy as np
import pandas as pd
import librosa
import hashlib
import soundfile as sf
from dataclasses import dataclass

from datasets import Dataset, DatasetDict, concatenate_datasets
from transformers import (
    Qwen2AudioForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from tqdm import tqdm
import argparse

# --------- optional fast resample ---------
try:
    import torchaudio
    _HAS_TORCHAUDIO = True
except Exception:
    _HAS_TORCHAUDIO = False

# ----------------------------
# 建议把 HF 缓存迁到大盘（可按需修改路径）
# ----------------------------
os.environ.setdefault("HF_HOME", "/mnt/data1/chendazhong/Whisper_MCE/huggingface_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(os.environ["HF_HOME"], "transformers"))
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(os.environ["HF_HOME"], "datasets"))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(os.environ["HF_HOME"], "hub"))

# 设置设备/加速开关（3090 支持 TF32）
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ============================
# Collator：用 AutoProcessor.pad 统一对齐，自动产出 feature_attention_mask
# ============================
from dataclasses import dataclass
import torch, numpy as np

@dataclass
class Qwen2AudioDataCollator:
    processor: any            # 用它的 tokenizer
    audio_tok_id: int = None  # 运行时自动发现

    def _get_audio_tok_id(self, tokenizer):
        if self.audio_tok_id is not None:
            return self.audio_tok_id
        # 常见命名优先尝试
        for tok in ["<|audio|>", "<|AUDIO|>", "<|Audio|>"]:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if tid is not None and tid != tokenizer.unk_token_id:
                self.audio_tok_id = tid
                return tid
        # fallback：在新增词表里搜含“audio”的特殊符号
        try:
            for tok in tokenizer.get_added_vocab().keys():
                if "audio" in tok.lower():
                    tid = tokenizer.convert_tokens_to_ids(tok)
                    if tid is not None and tid != tokenizer.unk_token_id:
                        self.audio_tok_id = tid
                        return tid
        except Exception:
            pass
        raise RuntimeError("找不到音频占位符 special token（例如 <|audio|>）。请检查 tokenizer.additional_special_tokens")

    def __call__(self, features):
        tok = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        audio_id = self._get_audio_tok_id(tok)

        # 1) 先把占位符插到每条样本 input_ids 最前面，并同步扩展 labels
        text_items = []
        labels_list = []
        for f in features:
            # 原始 ids / labels
            ids = f["input_ids"]
            labs = f["labels"]
            # 在最前面插一个音频占位符；该位置不参与监督
            new_ids = [audio_id] + ids
            new_labs = [-100] + labs
            text_items.append({"input_ids": new_ids})
            labels_list.append(new_labs)

        # 2) 文本 pad（让 tokenizer 生成 attention_mask）
        text_batch = tok.pad(text_items, padding=True, return_tensors="pt")
        input_ids = text_batch["input_ids"]           # (B, T)
        attention_mask = text_batch["attention_mask"] # (B, T)

        # 3) labels pad 到文本长度（pad=-100）
        max_len = input_ids.size(1)
        padded_labels = torch.full((len(labels_list), max_len), -100, dtype=torch.long)
        for i, lab in enumerate(labels_list):
            L = min(len(lab), max_len)
            if L > 0:
                padded_labels[i, :L] = torch.tensor(lab[:L], dtype=torch.long)
        labels = padded_labels

        # 4) 音频特征：懒加载 .npy，按帧数 0-pad，并生成 feature_attention_mask
        feats_list = []
        for f in features:
            arr = np.load(f["input_features_path"], mmap_mode="r")  # (F, M) float16
            feats_list.append(torch.from_numpy(np.asarray(arr, dtype=np.float32)))  # -> (F, M) float32

        mel_bins = feats_list[0].size(1)
        max_frames = max(t.size(0) for t in feats_list)

        batch_feats = torch.zeros((len(feats_list), max_frames, mel_bins), dtype=torch.float32)
        feat_attn_mask = torch.zeros((len(feats_list), max_frames), dtype=torch.long)
        for i, t in enumerate(feats_list):
            F = t.size(0)
            batch_feats[i, :F, :] = t
            feat_attn_mask[i, :F] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "input_features": batch_feats,                # (B, F, M)
            "feature_attention_mask": feat_attn_mask,     # (B, F)
        }



# ============================
# 主类：数据准备 / 训练 / 评估合并
# ============================
class CantoneseAudioFinetuner:
    def __init__(self, args):
        self.args = args
        self.model_name = "Qwen/Qwen2-Audio-7B-Instruct"
        self.instruction_path = args.instruction_path
        self.audio_text_path = args.audio_text_path
        self.output_dir = args.output_dir
        self.cache_dir = args.cache_dir
        self.epochs = args.epochs
        self.batch_size = args.batch_size
        self.learning_rate = args.learning_rate
        self.chunk_size = args.chunk_size
        self.force_reprocess = args.force_reprocess

        # 目录
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        self.feat_cache_dir = os.path.join(self.output_dir, "audio_feat_cache")
        os.makedirs(self.feat_cache_dir, exist_ok=True)

        # Processor（含 tokenizer + feature_extractor）
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        )
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token is None and hasattr(self.tokenizer, "eos_token"):
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 音频路径映射
        self.audio_path_map = self.build_audio_path_map()

        # 预处理分块
        self.processed_chunks_dir = os.path.join(self.output_dir, "processed_chunks_mm")
        os.makedirs(self.processed_chunks_dir, exist_ok=True)
        self.prepare_chunks()

        # 载入分块数据
        self.dataset = self.load_chunked_dataset()

        # 4-bit 量化配置
        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        # 模型 + LoRA
        self.model = self.load_model()

        # 训练参数
        self.training_args = self.set_training_args()

    # --------- 音频特征缓存/读取 ---------
    def _compute_or_load_feats(self, audio_path):
        target_sr = self.processor.feature_extractor.sampling_rate
        key = hashlib.md5(audio_path.encode("utf-8")).hexdigest() + ".npy"
        cache_path = os.path.join(self.feat_cache_dir, key)

        if os.path.exists(cache_path):
            return np.load(cache_path, mmap_mode="r")  # (F, M) float16

        # 读音频
        wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if wav.ndim > 1:  # 下混为单声道
            wav = wav.mean(axis=1)

        # 重采样
        if sr != target_sr:
            if _HAS_TORCHAUDIO:
                wav_t = torch.from_numpy(wav).unsqueeze(0)
                wav = torchaudio.functional.resample(wav_t, sr, target_sr).squeeze(0).numpy()
                sr = target_sr
            else:
                # 用 librosa 兜底重采样
                wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
                sr = target_sr

        feats = self.processor.feature_extractor(
            wav, sampling_rate=target_sr, return_tensors=None
        )["input_features"][0].astype(np.float16)
        np.save(cache_path, feats)
        return feats

    # ----------------------------
    # 数据准备
    # ----------------------------
    def build_audio_path_map(self):
        audio_map = {}
        with open(self.audio_text_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                audio_filename = os.path.basename(item['audio']['path']).rsplit('.', 1)[0]
                audio_map[audio_filename] = {
                    'full_path': item['audio']['path'],
                    'sentence': item['sentence'],
                    'duration': item['duration']
                }
        return audio_map

    def build_text_prompt(self, sample):
        return (
            f"<|context|>字所在句子：{sample['context_sentence']}<|end_of_context|>\n"
            f"<|instruction|>{sample['instruction']}<|end_of_instruction|>\n"
        )
    def _feat_cache_key(self, audio_path):
        return os.path.join(self.feat_cache_dir, hashlib.md5(audio_path.encode("utf-8")).hexdigest() + ".npy")

    def _ensure_feat_cached(self, audio_path):
        path = self._feat_cache_key(audio_path)
        if not os.path.exists(path):
            _ = self._compute_or_load_feats(audio_path)  # 内部会np.save(path)
        return path
    
    def prepare_example(self, sample):
        max_txt_len = 512

        # 1) 只确保特征已缓存，并拿到缓存文件路径
        feat_path = self._ensure_feat_cached(sample["audio_path"])  # e.g. /.../audio_feat_cache/<md5>.npy

        # 2) 文本编码
        prompt_text = self.build_text_prompt(sample)
        answer_text = sample["response"]

        prompt_enc = self.tokenizer(prompt_text, add_special_tokens=False, truncation=False,
                                    padding=False, return_tensors="pt")
        answer_enc = self.tokenizer(answer_text, add_special_tokens=False, truncation=True,
                                    max_length=max_txt_len, padding=False, return_tensors="pt")

        prompt_ids = prompt_enc["input_ids"][0]
        answer_ids = answer_enc["input_ids"][0]

        total_len = prompt_ids.size(0) + answer_ids.size(0)
        if total_len > max_txt_len:
            keep_prompt = max(0, max_txt_len - answer_ids.size(0))
            prompt_ids = prompt_ids[-keep_prompt:]

        input_ids = torch.cat([prompt_ids, answer_ids], dim=0)
        attention_mask = torch.ones_like(input_ids)

        if prompt_ids.numel() > 0:
            labels = torch.cat([torch.full_like(prompt_ids, -100), answer_ids], dim=0)
        else:
            labels = answer_ids.clone()

        return {
            "input_features_path": feat_path,             # ← 只存路径
            "input_ids": input_ids.cpu().tolist(),
            "attention_mask": attention_mask.cpu().tolist(),
            "labels": labels.cpu().tolist(),
            "audio_path": sample["audio_path"],
            "context_sentence": sample["context_sentence"],
            "instruction": sample["instruction"],
            "response": sample["response"],
        }

    def prepare_chunks(self):
        existing = [p for p in os.listdir(self.processed_chunks_dir) if p.startswith("chunk_")]
        if existing and not self.force_reprocess:
            print(f"发现已处理分块（多模态），跳过预处理阶段（目录：{self.processed_chunks_dir}）")
            return
        if existing and self.force_reprocess:
            print(f"force_reprocess=True，清空旧分块：{self.processed_chunks_dir}")
            for p in existing:
                full = os.path.join(self.processed_chunks_dir, p)
                if os.path.isdir(full):
                    for root, dirs, files in os.walk(full, topdown=False):
                        for name in files:
                            os.remove(os.path.join(root, name))
                        for name in dirs:
                            os.rmdir(os.path.join(root, name))
                    os.rmdir(full)
                else:
                    os.remove(full)

        with open(self.instruction_path, 'r', encoding='utf-8') as f:
            instruction_data = json.load(f)

        raw_samples = []
        for item in tqdm(instruction_data, desc="初步过滤数据"):
            audio_key = item['audio']
            audio_info = self.audio_path_map.get(audio_key)
            if not audio_info:
                continue

            word = item.get('word', '')
            full_audio_path = audio_info['full_path']
            context_sentence = audio_info['sentence']

            # 封闭式指令
            for closed in item.get('closed_instructions', []):
                raw_samples.append({
                    'audio_path': full_audio_path,
                    'word': word,
                    'context_sentence': context_sentence,
                    'instruction': closed['question'],
                    'response': closed['answer'],
                    'type': 'closed'
                })

            # 开放式指令（过滤质量）
            open_ins = item.get('open_instruction', {})
            ans = open_ins.get('answer', '')
            if "not able to assist" not in ans and len(ans) > 20:
                raw_samples.append({
                    'audio_path': full_audio_path,
                    'word': word,
                    'context_sentence': context_sentence,
                    'instruction': open_ins.get('question', ''),
                    'response': ans,
                    'type': 'open'
                })

        if not raw_samples:
            raise ValueError("无有效样本，请检查数据匹配性")
        print(f"初步过滤后有效样本数：{len(raw_samples)}")

        total_chunks = (len(raw_samples) + self.chunk_size - 1) // self.chunk_size
        for i in range(total_chunks):
            start = i * self.chunk_size
            end = min((i + 1) * self.chunk_size, len(raw_samples))
            chunk = raw_samples[start:end]
            print(f"处理分块 {i+1}/{total_chunks}（样本范围：{start}-{end}）")

            chunk_df = pd.DataFrame(chunk)
            chunk_dataset = Dataset.from_pandas(chunk_df)

            processed_chunk = chunk_dataset.map(
                self.prepare_example,
                remove_columns=chunk_dataset.column_names,
                num_proc=4,                 # ↓ 并发
                writer_batch_size=64,       # ↓ 写入批量
                desc=f"音频+文本处理 分块 {i+1}",
            )


            chunk_path = os.path.join(self.processed_chunks_dir, f"chunk_{i}.arrow")
            processed_chunk.save_to_disk(chunk_path)

        print(f"所有分块已保存至：{self.processed_chunks_dir}")

    def load_chunked_dataset(self):
        chunk_files = sorted(
            [p for p in os.listdir(self.processed_chunks_dir) if p.startswith("chunk_")],
            key=lambda x: int(x.split('_')[1].split('.')[0])
        )
        chunks = []
        for chunk_file in tqdm(chunk_files, desc="加载分块数据"):
            chunk_path = os.path.join(self.processed_chunks_dir, chunk_file)
            chunk = Dataset.load_from_disk(chunk_path)
            chunks.append(chunk)

        full_dataset = concatenate_datasets(chunks)
        print(f"合并后总样本数：{len(full_dataset)}")

        train_val = full_dataset.train_test_split(test_size=0.1, seed=42)
        return DatasetDict({
            'train': train_val['train'],
            'validation': train_val['test']
        })

    # ----------------------------
    # 模型与训练
    # ----------------------------
    def load_model(self):
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            self.model_name,
            quantization_config=self.bnb_config,
            device_map='auto',
            trust_remote_code=True,
            torch_dtype=torch.float16,
            cache_dir=self.cache_dir,
        )

        model = prepare_model_for_kbit_training(model)
        model.config.pad_token_id = self.tokenizer.pad_token_id
        model.config.use_cache = False  # 训练期关闭 KV 缓存

        # 可选：Flash-Attn2
        try:
            model.set_default_attn_implementation("flash_attention_2")
        except Exception:
            pass

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=[
                'q_proj', 'k_proj', 'v_proj', 'o_proj',
                'gate_proj', 'up_proj', 'down_proj',
            ],
            lora_dropout=0.05,
            bias='none',
            task_type='CAUSAL_LM'
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        return model

    def set_training_args(self):
        common = dict(
            output_dir=self.output_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            gradient_accumulation_steps=4,
            warmup_steps=200,
            learning_rate=self.learning_rate,
            weight_decay=0.01,
            logging_dir=f"{self.output_dir}/logs",
            logging_steps=200,
            # ---- 用 steps 周期保存/评估，更快产出模型文件 ----
            save_strategy='steps',
            save_steps=5000,          # 可按需调小，比如 2000/5000
            load_best_model_at_end=False,  # 用 steps 策略时先关掉基于 eval 的 best 模型
            fp16=True,
            report_to='tensorboard',
            remove_unused_columns=False,
            optim='paged_adamw_8bit',
            max_grad_norm=1.0,
            dataloader_num_workers=8,
            save_total_limit=2,
            gradient_checkpointing=False,
        )
        try:
            # 新版 transformers
            return TrainingArguments(evaluation_strategy='no', **common)
        except TypeError:
            # 旧版 transformers（不支持 evaluation_strategy）
            return TrainingArguments(eval_strategy='no', **common)



    def train(self):
        data_collator = Qwen2AudioDataCollator(self.processor)

        drop_cols = [c for c in self.dataset['train'].column_names
                     if c in ('audio_path', 'word', 'context_sentence', 'instruction', 'response', 'text')]
        train_ds = self.dataset['train'].remove_columns(drop_cols)
        eval_ds = self.dataset['validation'].remove_columns(drop_cols)

        trainer = Trainer(
            model=self.model,
            args=self.training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=data_collator,
        )
        print("开始训练...")
        trainer.train()

        self.model.save_pretrained(f"{self.output_dir}/lora_weights")
        self.processor.save_pretrained(f"{self.output_dir}/tokenizer")
        print(f"LoRA权重已保存至 {self.output_dir}/lora_weights")

    def evaluate_and_merge(self):
        base_model = Qwen2AudioForConditionalGeneration.from_pretrained(
            self.model_name,
            device_map='auto',
            trust_remote_code=True,
            torch_dtype=torch.float16,
            cache_dir=self.cache_dir,
        )
        base_model.config.pad_token_id = self.tokenizer.pad_token_id

        lora_model = PeftModel.from_pretrained(base_model, f"{self.output_dir}/lora_weights")
        merged_model = lora_model.merge_and_unload()
        merged_model.save_pretrained(f"{self.output_dir}/merged_model")
        print(f"合并后的模型已保存至 {self.output_dir}/merged_model")

        # 抽 10 条评估
        val_samples = self.dataset['validation'].shuffle(seed=42).select(range(min(10, len(self.dataset['validation']))))
        correct = 0
        for sample in tqdm(val_samples, desc="评估模型"):
            # 音频特征（缓存）
            feats_np = self._compute_or_load_feats(sample["audio_path"])  # (F, M) float16
            input_features = torch.tensor(feats_np, dtype=torch.float32).unsqueeze(0).to(device)
            feat_mask = torch.ones((1, input_features.shape[1]), dtype=torch.long).to(device)

            # 文本提示
            # 文本提示
            prompt = self.build_text_prompt(sample)
            text_enc = self.tokenizer(prompt, truncation=True, max_length=512, padding=False, return_tensors="pt")

            # 插入音频占位符 special token
            def _find_audio_id(tok):
                for tok_str in ["<|audio|>", "<|AUDIO|>", "<|Audio|>"]:
                    tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                    if tid is not None and tid != self.tokenizer.unk_token_id:
                        return tid
                # fallback: 在新增词表里搜
                for k in self.tokenizer.get_added_vocab().keys():
                    if "audio" in k.lower():
                        tid = self.tokenizer.convert_tokens_to_ids(k)
                        if tid is not None and tid != self.tokenizer.unk_token_id:
                            return tid
                raise RuntimeError("找不到音频占位符 special token")

            audio_id = _find_audio_id(self.tokenizer)
            input_ids = torch.cat(
                [torch.tensor([[audio_id]], device=device), text_enc["input_ids"].to(device)],
                dim=1
            )
            attn_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)


            with torch.no_grad():
                outputs = merged_model.generate(
                    input_features=input_features,
                    feature_attention_mask=feat_mask,
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=150,
                    temperature=0.4,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            generated = self.processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()
            true = sample['response'].strip()

            pred_clean = generated.replace(' ', '').replace('。', '').replace('，', '')
            true_clean = true.replace(' ', '').replace('。', '').replace('，', '')
            if pred_clean == true_clean:
                correct += 1

            print(f"问题: {sample['instruction']}")
            print(f"预测: {generated}")
            print(f"真实: {true}\n")

        print(f"评估准确率: {correct/len(val_samples):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen2-Audio 粤语指令微调（多模态兼容版：手动分路）")
    parser.add_argument("--instruction_path", type=str,
                        default="/mnt/data1/chendazhong/Whisper_MCE/cantonese_instruction_data.json")
    parser.add_argument("--audio_text_path", type=str,
                        default="/mnt/data1/chendazhong/Whisper_MCE/converted_data.jsonl")
    parser.add_argument("--output_dir", type=str,
                        default="/mnt/data1/chendazhong/Whisper_MCE/qwen2_audio_finetuned")
    parser.add_argument("--cache_dir", type=str,
                        default="/mnt/data1/chendazhong/Whisper_MCE/huggingface_cache")
    parser.add_argument("--chunk_size", type=int, default=10000,
                        help="每块处理的样本数，越小内存占用越低")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--force_reprocess", action="store_true",
                        help="若已存在旧分块，强制重建（用于从纯文本分块迁移到多模态分块）")

    args = parser.parse_args()

    finetuner = CantoneseAudioFinetuner(args)
    finetuner.train()
    finetuner.evaluate_and_merge()
