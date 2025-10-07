from fastapi import APIRouter, UploadFile, File, Depends, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uuid
from api.controllers import (
    start_experiment,
    get_experiment_status,
    get_experiment_results,
    list_experiments,
    cancel_experiment,
    upload_data_file
)
from api.schemas import ExperimentRequest, ExperimentResponse, ExperimentStatus

router = APIRouter()

@router.post("/experiments", response_model=ExperimentResponse)
async def create_experiment(
    request: ExperimentRequest,
    background_tasks: BackgroundTasks
):
    experiment_id = str(uuid.uuid4())
    background_tasks.add_task(
        start_experiment,
        experiment_id=experiment_id,
        data_path=request.data_path,
        decoding_strategy=request.decoding_strategy,
        model_names=request.model_names
    )
    return {"experiment_id": experiment_id, "status": "started"}

@router.get("/experiments/{experiment_id}/status", response_model=ExperimentStatus)
async def get_status(experiment_id: str):
    return get_experiment_status(experiment_id)

@router.get("/experiments/{experiment_id}/results")
async def get_results(experiment_id: str):
    results = get_experiment_results(experiment_id)
    if results:
        return JSONResponse(content=results)
    return JSONResponse(content={"error": "Results not found"}, status_code=404)

@router.get("/experiments/{experiment_id}/results/download")
async def download_results(experiment_id: str):
    file_path = get_experiment_results(experiment_id, return_path=True)
    if file_path and os.path.exists(file_path):
        return FileResponse(
            path=file_path,
            filename=f"results_{experiment_id}.json",
            media_type="application/json"
        )
    return JSONResponse(content={"error": "Results file not found"}, status_code=404)

@router.get("/experiments", response_model=List[ExperimentResponse])
async def list_all_experiments():
    return list_experiments()

@router.delete("/experiments/{experiment_id}")
async def cancel_experiment_route(experiment_id: str):
    success = cancel_experiment(experiment_id)
    if success:
        return {"message": "Experiment cancelled successfully"}
    return JSONResponse(content={"error": "Experiment not found"}, status_code=404)

@router.post("/data/upload")
async def upload_data(file: UploadFile = File(...)):
    file_path = upload_data_file(file)
    return {"message": "File uploaded successfully", "file_path": file_path}

@router.get("/models")
async def get_available_models():
    from config.model_configs import MODELS
    return {
        "audio_models": [name for name, cfg in MODELS.items() if cfg["use_audio"]],
        "text_only_models": [name for name, cfg in MODELS.items() if not cfg["use_audio"]]
    }
