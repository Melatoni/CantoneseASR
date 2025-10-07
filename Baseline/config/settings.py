import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

BASE_DIR = Path(__file__).parent.parent.resolve()

class Settings:
    # API Settings
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", 8000))
    ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
    
    # Data Settings
    DEFAULT_DATA_PATH = os.getenv("DEFAULT_DATA_PATH", str(BASE_DIR / "data" / "sampled_conerted_datasets.xlsx"))
    UPLOAD_DIR = os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads"))
    RESULTS_DIR = os.getenv("RESULTS_DIR", str(BASE_DIR / "results"))
    
    # Model Settings
    DEVICE = os.getenv("DEVICE", "cuda" if os.getenv("USE_CUDA", "False").lower() == "true" else "cpu")
    MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", 16))
    MAX_SAMPLES = int(os.getenv("MAX_SAMPLES", 5000))
    SEED = int(os.getenv("SEED", 42))
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_DIR = os.getenv("LOG_DIR", str(BASE_DIR / "logs"))
    
    # Performance
    API_TIMEOUT = int(os.getenv("API_TIMEOUT", 60))
    RETRY_ATTEMPTS = int(os.getenv("RETRY_ATTEMPTS", 3))
    BATCH_PROCESS_DELAY = float(os.getenv("BATCH_PROCESS_DELAY", 0.5))

settings = Settings()
