import os
import time
import json
import numpy as np
from typing import List, Dict, Any, Optional, Callable
from data.loader import DataLoader
from data.processor import DataProcessor
from models.manager import ModelManager
from utils.metrics import calculate_cer
from config.settings import settings
from config.model_configs import MODELS, ALL_MODEL_NAMES
from utils.logger import setup_logger

logger = setup_logger(__name__)

def run_experiment(
    data_path: str,
    decoding_strategy: int = 1,
    model_names: Optional[List[str]] = None,
    progress_callback: Optional[Callable[[float], None]] = None
) -> List[Dict[str, Any]]:
    start_time = time.time()
    logger.info(f"Starting experiment with strategy {decoding_strategy}-best")
    
    model_names = model_names or ALL_MODEL_NAMES
    valid_models = [name for name in model_names if name in MODELS]
    logger.info(f"Using models: {', '.join(valid_models)}")
    
    data_loader = DataLoader(data_path)
    data = data_loader.load()
    total_samples = min(len(data), settings.MAX_SAMPLES)
    data = data[:total_samples]
    logger.info(f"Loaded {len(data)} samples from {data_path}")
    
    data_processor = DataProcessor()
    processed_data = data_processor.process(data)
    
    model_manager = ModelManager()
    model_manager.load_models(valid_models)
    
    results = []
    batch_size = settings.MAX_BATCH_SIZE
    
    for i in range(0, len(processed_data), batch_size):
        batch = processed_data[i:i+batch_size]
        batch_results = process_batch(
            batch, 
            model_manager, 
            valid_models, 
            decoding_strategy
        )
        results.extend(batch_results)
        
        progress = (i + len(batch)) / len(processed_data) * 100
        if progress_callback:
            progress_callback(progress)
        
        logger.info(f"Processed {i + len(batch)}/{len(processed_data)} samples ({progress:.1f}%)")
        time.sleep(settings.BATCH_PROCESS_DELAY)
        
        if check_cancellation():
            logger.info("Experiment cancelled")
            return results
    
    elapsed_time = time.time() - start_time
    logger.info(f"Experiment completed in {elapsed_time:.2f} seconds")
    
    return results

def process_batch(
    batch: List[Dict[str, Any]],
    model_manager: Any,
    model_names: List[str],
    decoding_strategy: int
) -> List[Dict[str, Any]]:
    results = []
    
    for item in batch:
        result = process_single_item(item, model_manager, model_names, decoding_strategy)
        results.append(result)
    
    return results

def process_single_item(
    item: Dict[str, Any],
    model_manager: Any,
    model_names: List[str],
    decoding_strategy: int
) -> Dict[str, Any]:
    result = {
        "audio": item["audio"],
        "sentence": item["sentence"],
        "duration": item["duration"],
        "language": item["language"],
        "ASR1": item["ASR1"],
        "CER1": item["CER1"]
    }
    
    audio_path = item["audio"]["full_path"]
    initial_text = item["ASR1"]
    reference = item["sentence"]
    
    for model_name in model_names:
        try:
            model_info = MODELS[model_name]
            asr_index = model_info["asr_index"]
            
            correction_result = model_manager.correct(
                model_name,
                audio_path=audio_path if model_info["use_audio"] else None,
                initial_text=initial_text,
                decoding_strategy=decoding_strategy
            )
            
            corrected_text = correction_result["text"]
            cer = calculate_cer(reference, corrected_text)
            
            result[f"ASR{asr_index}"] = corrected_text
            result[f"CER{asr_index}"] = cer
            result[f"ASR{asr_index}_{decoding_strategy}best"] = correction_result["n_best"]
            
        except Exception as e:
            logger.warning(f"Error processing {model_name} for {audio_path}: {str(e)}")
            asr_index = MODELS[model_name]["asr_index"]
            result[f"ASR{asr_index}"] = initial_text
            result[f"CER{asr_index}"] = 1.0
    
    return result

def check_cancellation() -> bool:
    return False
