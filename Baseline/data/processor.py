import os
import json
import librosa
from typing import List, Dict, Any
from utils.audio import get_audio_duration
from utils.metrics import calculate_cer
from config.settings import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

class DataProcessor:
    def process(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        processed = []
        
        for item in data:
            try:
                processed_item = self._process_single(item)
                processed.append(processed_item)
            except Exception as e:
                logger.warning(f"Error processing item: {str(e)}")
                continue
        
        return processed
    
    def _process_single(self, item: Dict[str, Any]) -> Dict[str, Any]:
        processed = item.copy()
        
        self._resolve_audio_path(processed)
        self._ensure_duration(processed)
        self._ensure_cer1(processed)
        self._determine_dataset(processed)
        
        return processed
    
    def _resolve_audio_path(self, item: Dict[str, Any]) -> None:
        if "audio" in item and "path" in item["audio"]:
            original_path = item["audio"]["path"]
            base_name = os.path.basename(original_path)
            
            possible_paths = [
                original_path,
                os.path.join(settings.AUDIO_DIR, base_name),
                os.path.join(os.path.dirname(settings.DEFAULT_DATA_PATH), "clips", base_name),
                os.path.join(os.path.dirname(settings.DEFAULT_DATA_PATH), "Audio", base_name)
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    item["audio"]["full_path"] = path
                    return
            
            item["audio"]["full_path"] = original_path
            logger.warning(f"Audio file not found: {original_path}")
    
    def _ensure_duration(self, item: Dict[str, Any]) -> None:
        if "duration" not in item or item["duration"] is None:
            if "audio" in item and "full_path" in item["audio"]:
                try:
                    duration = get_audio_duration(item["audio"]["full_path"])
                    item["duration"] = duration
                except Exception as e:
                    logger.warning(f"Could not calculate duration: {str(e)}")
                    item["duration"] = 0.0
            else:
                item["duration"] = 0.0
    
    def _ensure_cer1(self, item: Dict[str, Any]) -> None:
        if "CER1" not in item or item["CER1"] is None:
            if "sentence" in item and "ASR1" in item:
                item["CER1"] = calculate_cer(item["sentence"], item["ASR1"])
            else:
                item["CER1"] = 1.0
    
    def _determine_dataset(self, item: Dict[str, Any]) -> None:
        if "dataset" not in item:
            if "audio" in item and "path" in item["audio"]:
                path = item["audio"]["path"].lower()
                if "common_voice" in path:
                    item["dataset"] = "Common Voice"
                elif "mce" in path:
                    item["dataset"] = "MCE"
                elif "mdcc" in path:
                    item["dataset"] = "MDCC"
                else:
                    item["dataset"] = "Unknown"
            else:
                item["dataset"] = "Unknown"
