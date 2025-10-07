import os
import time
from typing import List, Dict, Any, Optional
from config.model_configs import MODELS
from config.settings import settings
from models.api_models import APIModelManager
from models.local_models import LocalModelManager
from utils.logger import setup_logger

logger = setup_logger(__name__)

class ModelManager:
    def __init__(self):
        self.api_manager = APIModelManager()
        self.local_manager = LocalModelManager()
        self.loaded_models = set()
    
    def load_models(self, model_names: List[str]) -> None:
        api_models = []
        local_models = []
        
        for name in model_names:
            if name not in MODELS:
                logger.warning(f"Model {name} not found in configuration")
                continue
                
            if MODELS[name]["type"] == "api":
                api_models.append(name)
            else:
                local_models.append(name)
        
        if local_models:
            logger.info(f"Loading local models: {', '.join(local_models)}")
            self.local_manager.load_models(local_models)
            self.loaded_models.update(local_models)
        
        if api_models:
            logger.info(f"Preparing API models: {', '.join(api_models)}")
            self.loaded_models.update(api_models)
    
    def unload_models(self, model_names: Optional[List[str]] = None) -> None:
        if not model_names:
            self.local_manager.unload_all()
            self.loaded_models.clear()
            return
            
        local_to_unload = [name for name in model_names if MODELS[name]["type"] == "huggingface"]
        self.local_manager.unload_models(local_to_unload)
        
        for name in model_names:
            if name in self.loaded_models:
                self.loaded_models.remove(name)
    
    def correct(
        self,
        model_name: str,
        audio_path: Optional[str] = None,
        initial_text: str = "",
        decoding_strategy: int = 1
    ) -> Dict[str, Any]:
        if model_name not in self.loaded_models:
            self.load_models([model_name])
        
        model_info = MODELS[model_name]
        
        if model_info["type"] == "api":
            return self.api_manager.correct(
                model_name,
                audio_path=audio_path,
                initial_text=initial_text,
                decoding_strategy=decoding_strategy
            )
        else:
            return self.local_manager.correct(
                model_name,
                audio_path=audio_path,
                initial_text=initial_text,
                decoding_strategy=decoding_strategy
            )
    
    def is_loaded(self, model_name: str) -> bool:
        return model_name in self.loaded_models
    
    def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        return MODELS.get(model_name)
