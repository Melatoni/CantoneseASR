from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from enum import Enum

class DecodingStrategy(str, Enum):
    best_1 = "1best"
    best_5 = "5best"
    best_10 = "10best"

class ExperimentRequest(BaseModel):
    data_path: str
    decoding_strategy: DecodingStrategy = DecodingStrategy.best_1
    model_names: Optional[List[str]] = None

class ExperimentStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"

class ExperimentResponse(BaseModel):
    experiment_id: str
    status: ExperimentStatus
    progress: Optional[float] = 0.0
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

class CorrectionResult(BaseModel):
    audio_path: str
    sentence: str
    duration: float
    language: str
    ASR1: str
    CER1: float
    ASR2: Optional[str] = None
    CER2: Optional[float] = None
    ASR3: Optional[str] = None
    CER3: Optional[float] = None
    ASR4: Optional[str] = None
    CER4: Optional[float] = None
    ASR5: Optional[str] = None
    CER5: Optional[float] = None
    ASR6: Optional[str] = None
    CER6: Optional[float] = None
    ASR7: Optional[str] = None
    CER7: Optional[float] = None
    ASR8: Optional[str] = None
    CER8: Optional[float] = None
