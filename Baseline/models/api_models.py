import os
import time
import json
import base64
import requests
from typing import Dict, Any, Optional, List
import openai
from config.model_configs import MODELS
from config.settings import settings
from prompts.templates import get_prompt
from utils.audio import load_audio, resample_audio
from utils.logger import setup_logger

logger = setup_logger(__name__)

class APIModelManager:
    def __init__(self):
        self._initialize_clients()
    
    def _initialize_clients(self) -> None:
        openai.api_key = settings.OPENAI_API_KEY
    
    def correct(
        self,
        model_name: str,
        audio_path: Optional[str] = None,
        initial_text: str = "",
        decoding_strategy: int = 1
    ) -> Dict[str, Any]:
        model_info = MODELS[model_name]
        
        if model_name == "ChatGPT-4o":
            return self._chatgpt_correct(model_info, audio_path, initial_text, decoding_strategy)
        elif model_name == "Gemini-2.5-Pro":
            return self._gemini_correct(model_info, audio_path, initial_text, decoding_strategy)
        else:
            raise ValueError(f"Unsupported API model: {model_name}")
    
    def _chatgpt_correct(
        self,
        model_info: Dict[str, Any],
        audio_path: Optional[str],
        initial_text: str,
        decoding_strategy: int
    ) -> Dict[str, Any]:
        prompt = get_prompt(
            model_info["model_name"],
            initial_text,
            model_info["use_audio"] and audio_path is not None
        )
        
        messages = [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]}
        ]
        
        if model_info["use_audio"] and audio_path and os.path.exists(audio_path):
            try:
                with open(audio_path, "rb") as f:
                    audio_data = f.read()
                
                audio_b64 = base64.b64encode(audio_data).decode("utf-8")
                messages[1]["content"] = [
                    {"type": "text", "text": prompt["user"]},
                    {"type": "image_url", "image_url": {"url": f"data:audio/mp3;base64,{audio_b64}"}}
                ]
            except Exception as e:
                logger.warning(f"Error processing audio for ChatGPT: {str(e)}")
        
        params = {
            "model": model_info["model_name"],
            "messages": messages,
            "n": decoding_strategy,
            "temperature": 0.7 if decoding_strategy > 1 else 0.0,
            "timeout": settings.API_TIMEOUT
        }
        
        for attempt in range(settings.RETRY_ATTEMPTS):
            try:
                response = openai.ChatCompletion.create(** params)
                
                corrected_texts = [choice.message.content.strip() for choice in response.choices]
                return self._format_result(corrected_texts, decoding_strategy)
            except Exception as e:
                logger.warning(f"ChatGPT attempt {attempt + 1} failed: {str(e)}")
                if attempt < settings.RETRY_ATTEMPTS - 1:
                    time.sleep(2 **attempt)
        
        return self._format_result([initial_text], decoding_strategy)
    
    def _gemini_correct(
        self,
        model_info: Dict[str, Any],
        audio_path: Optional[str],
        initial_text: str,
        decoding_strategy: int
    ) -> Dict[str, Any]:
        prompt = get_prompt(
            model_info["model_name"],
            initial_text,
            model_info["use_audio"] and audio_path is not None
        )
        
        parts = [{"text": prompt["system"]}, {"text": prompt["user"]}]
        
        if model_info["use_audio"] and audio_path and os.path.exists(audio_path):
            try:
                with open(audio_path, "rb") as f:
                    audio_data = f.read()
                
                audio_b64 = base64.b64encode(audio_data).decode("utf-8")
                parts.append({
                    "inline_data": {
                        "mime_type": "audio/mp3",
                        "data": audio_b64
                    }
                })
            except Exception as e:
                logger.warning(f"Error processing audio for Gemini: {str(e)}")
        
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_info['model_name']}:generateContent?key={model_info['api_key']}"
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.7 if decoding_strategy > 1 else 0.0,
                "maxOutputTokens": 200,
                "candidateCount": decoding_strategy
            }
        }
        
        for attempt in range(settings.RETRY_ATTEMPTS):
            try:
                response = requests.post(
                    url,
                    json=payload,
                    timeout=settings.API_TIMEOUT
                )
                response.raise_for_status()
                response_data = response.json()
                
                if "candidates" in response_data:
                    corrected_texts = [
                        candidate["content"]["parts"][0]["text"].strip()
                        for candidate in response_data["candidates"]
                    ]
                    return self._format_result(corrected_texts, decoding_strategy)
            except Exception as e:
                logger.warning(f"Gemini attempt {attempt + 1} failed: {str(e)}")
                if attempt < settings.RETRY_ATTEMPTS - 1:
                    time.sleep(2** attempt)
        
        return self._format_result([initial_text], decoding_strategy)
    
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
