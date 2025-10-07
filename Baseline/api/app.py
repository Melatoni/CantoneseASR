from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router as api_router
from config.settings import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

app = FastAPI(
    title="ASR Correction API",
    description="API for running ASR correction experiments with multiple models",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")

@app.get("/")
async def root():
    return {"message": "ASR Correction API is running", "version": "1.0.0"}

@app.on_event("startup")
async def startup_event():
    logger.info("Starting ASR Correction API")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down ASR Correction API")
