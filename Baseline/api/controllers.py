import os
import json
import time
import threading
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from services.experiment import run_experiment
from data.loader import DataLoader
from config.settings import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

experiments: Dict[str, Dict[str, Any]] = {}
experiment_results: Dict[str, Any] = {}

def start_experiment(
    experiment_id: str,
    data_path: str,
    decoding_strategy: str = "1best",
    model_names: Optional[List[str]] = None
) -> None:
    try:
        strategy_map = {
            "1best": 1,
            "5best": 5,
            "10best": 10
        }
        strategy = strategy_map.get(decoding_strategy, 1)
        
        experiments[experiment_id] = {
            "status": "running",
            "progress": 0.0,
            "started_at": datetime.now().isoformat(),
            "completed_at": None,
            "parameters": {
                "data_path": data_path,
                "decoding_strategy": decoding_strategy,
                "model_names": model_names
            }
        }
        
        results = run_experiment(
            data_path=data_path,
            decoding_strategy=strategy,
            model_names=model_names,
            progress_callback=lambda p: update_experiment_progress(experiment_id, p)
        )
        
        result_path = os.path.join(settings.RESULTS_DIR, f"experiment_{experiment_id}.json")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        experiments[experiment_id].update({
            "status": "completed",
            "progress": 100.0,
            "completed_at": datetime.now().isoformat()
        })
        experiment_results[experiment_id] = result_path
        
    except Exception as e:
        logger.error(f"Experiment {experiment_id} failed: {str(e)}")
        if experiment_id in experiments:
            experiments[experiment_id].update({
                "status": "failed",
                "error": str(e),
                "completed_at": datetime.now().isoformat()
            })

def update_experiment_progress(experiment_id: str, progress: float) -> None:
    if experiment_id in experiments:
        experiments[experiment_id]["progress"] = min(100.0, max(0.0, progress))

def get_experiment_status(experiment_id: str) -> Dict[str, Any]:
    if experiment_id not in experiments:
        return {"experiment_id": experiment_id, "status": "not_found"}
    
    exp = experiments[experiment_id]
    return {
        "experiment_id": experiment_id,
        "status": exp["status"],
        "progress": exp["progress"],
        "started_at": exp["started_at"],
        "completed_at": exp["completed_at"],
        "parameters": exp.get("parameters", {})
    }

def get_experiment_results(experiment_id: str, return_path: bool = False) -> Any:
    if experiment_id not in experiment_results:
        return None
    
    if return_path:
        return experiment_results[experiment_id]
    
    result_path = experiment_results[experiment_id]
    if os.path.exists(result_path):
        with open(result_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def list_experiments() -> List[Dict[str, Any]]:
    return [
        {
            "experiment_id": exp_id,
            "status": exp["status"],
            "progress": exp["progress"],
            "started_at": exp["started_at"],
            "completed_at": exp["completed_at"]
        }
        for exp_id, exp in experiments.items()
    ]

def cancel_experiment(experiment_id: str) -> bool:
    if experiment_id not in experiments:
        return False
    
    experiments[experiment_id]["status"] = "cancelled"
    return True

def upload_data_file(file) -> str:
    timestamp = int(time.time())
    filename = f"uploaded_data_{timestamp}_{file.filename}"
    file_path = os.path.join(settings.UPLOAD_DIR, filename)
    
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    
    with open(file_path, "wb") as buffer:
        buffer.write(file.file.read())
    
    return file_path
