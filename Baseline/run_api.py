import uvicorn
from api.app import app
from config.settings import settings
from utils.logger import setup_logger
import os

logger = setup_logger(__name__)

def main():
    os.makedirs(settings.LOG_DIR, exist_ok=True)
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.RESULTS_DIR, exist_ok=True)
    
    logger.info(f"Starting API server on {settings.API_HOST}:{settings.API_PORT}")
    uvicorn.run(
        "api.app:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=False,
        workers=4
    )

if __name__ == "__main__":
    main()
