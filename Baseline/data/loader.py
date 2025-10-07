import os
import json
import pandas as pd
from typing import List, Dict, Any
from config.settings import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

class DataLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.file_ext = os.path.splitext(file_path)[1].lower()
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")
    
    def load(self) -> List[Dict[str, Any]]:
        if self.file_ext == ".xlsx":
            return self._load_excel()
        elif self.file_ext == ".json":
            return self._load_json()
        elif self.file_ext == ".jsonl":
            return self._load_jsonl()
        else:
            raise ValueError(f"Unsupported file format: {self.file_ext}")
    
    def _load_excel(self) -> List[Dict[str, Any]]:
        df = pd.read_excel(self.file_path)
        data = []
        
        for _, row in df.iterrows():
            try:
                json_str = row[0]
                item = json.loads(json_str)
                data.append(item)
            except Exception as e:
                logger.warning(f"Error parsing row: {str(e)}")
                continue
        
        return data
    
    def _load_json(self) -> List[Dict[str, Any]]:
        with open(self.file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def _load_jsonl(self) -> List[Dict[str, Any]]:
        data = []
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line.strip())
                    data.append(item)
                except Exception as e:
                    logger.warning(f"Error parsing line: {str(e)}")
                    continue
        return data
