import os
import torch
import numpy as np
from typing import Dict, Any, Optional, List
import librosa
from transformers import GenerationConfig
from config.model_configs import MODELS
from config.settings import settings
from prompts.templates import get_prompt
from utils.audio import load_audio, resample_audio
from utils.logger import setup_logger

logger = setup_logger(__name__)

class LocalModelManager:
    def __init__(self):
        self.models = {}
        self.tokenizers = {}
        self.processors = {}
    
    def load_models(self, model_names: List[str]) -> None:
        for name in model_names:
            if name in self.models:
                continue
                
            model_info = MODELS[name]
            logger.info(f"Loading local model: {name}")
            
            from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
            
            model = AutoModelForCausalLM.from_pretrained(
                model_info["model_name"],
                device_map=settings.DEVICE,
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
            
            tokenizer = AutoTokenizer.from_pretrained(
                model_info.get("tokenizer_name", model_info["model_name"]),
                trust_remote_code=True
            )
            
            processor = None
            if "processor_name" in model_info:
                processor = AutoProcessor.from_pretrained(
                    model_info["processor_name"],
                    trust_remote_code=True
                )
            
            self.models[name] = model
            self.tokenizers[name] = tokenizer
            self.processors[name] = processor
    
    def unload_models(self, model_names: List[str]) -> None:
        for name in model_names:
            if name in self.models:
                del self.models[name]
                del self.tokenizers[name]
                if name in self.processors:
                    del self.processors[name]
                logger.info(f"Unloaded model: {name}")
                torch.cuda.empty_cache()
    
    def unload_all(self) -> None:
        model_names = list(self.models.keys())
        self.unload_models(model_names)
    
    def correct(
        self,
        model_name: str,
        audio_path: Optional[str] = None,
        initial_text: str = "",
        decoding_strategy: int = 1
    ) -> Dict[str, Any]:
        if model_name not in self.models:
            self.load_models([model_name])
        
        model = self.models[model_name]
        tokenizer = self.tokenizers[model_name]
        processor = self.processors.get(model_name)
        model_info = MODELS[model_name]
        
        prompt = get_prompt(
            model_name,
            initial_text,
            model_info["use_audio"] and audio_path is not None
        )
        
        full_prompt = f"{prompt['system']}\n{prompt['user']}"
        
        inputs = None
        if model_info["use_audio"] and audio_path and os.path.exists(audio_path):
            try:
                audio, sample_rate = load_audio(audio_path)
                if sample_rate != 16000:
                    audio = resample_audio(audio, sample_rate, 16000)
                
                if processor:
                    inputs = processor(
                        audio=audio,
                        text=full_prompt,
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    ).to(settings.DEVICE)
                else:
                    inputs = tokenizer(full_prompt, return_tensors="pt").to(settings.DEVICE)
            except Exception as e:
                logger.warning(f"Error processing audio for {model_name}: {str(e)}")
                inputs = tokenizer(full_prompt, return_tensors="pt").to(settings.DEVICE)
        else:
            inputs = tokenizer(full_prompt, return_tensors="pt").to(settings.DEVICE)
        
        generation_config = GenerationConfig(
            max_new_tokens=200,
            num_return_sequences=decoding_strategy,
            do_sample=True if decoding_strategy > 1 else False,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )
        
        try:
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    generation_config=generation_config
                )
            
            corrected_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            corrected_texts = [self._extract_correction(text, full_prompt) for text in corrected_texts]
            
            return self._format_result(corrected_texts, decoding_strategy)
        except Exception as e:
            logger.error(f"Error generating correction with {model_name}: {str(e)}")
            return self._format_result([initial_text], decoding_strategy)
        finally:
            if settings.DEVICE == "cuda":
                torch.cuda.empty_cache()
    
    def _extract_correction(self, full_response: str, prompt: str) -> str:
        if full_response.startswith(prompt):
            return full_response[len(prompt):].strip()
        return full_response.strip()
    
    def _format_result(self, texts: List[str], strategy: int) -> Dict[str, Any]:
        if not texts:
            return {"text": "", "n_best": []}
            
        n_best = [
            {"text": text, "confidence": 1.0 / (i + 1)}
            for i, text in enumerate(texts[:strategy])
        ]
        
        return {
            "text": texts[0],
            "n_best": n_best
        }
