import os
import numpy as np
import soundfile as sf
import librosa
from typing import Tuple, Optional

def load_audio(audio_path: str) -> Tuple[np.ndarray, int]:
    try:
        return sf.read(audio_path)
    except Exception:
        return librosa.load(audio_path, sr=None)

def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)

def get_audio_duration(audio_path: str) -> float:
    try:
        with sf.SoundFile(audio_path) as f:
            return len(f) / f.samplerate
    except Exception:
        return librosa.get_duration(filename=audio_path)

def audio_to_base64(audio_path: str) -> Optional[str]:
    if not os.path.exists(audio_path):
        return None
    
    try:
        with open(audio_path, "rb") as audio_file:
            import base64
            return base64.b64encode(audio_file.read()).decode('utf-8')
    except Exception:
        return None

def split_audio_chunks(audio: np.ndarray, sample_rate: int, chunk_duration: int = 30) -> List[np.ndarray]:
    chunk_size = sample_rate * chunk_duration
    return [audio[i:i+chunk_size] for i in range(0, len(audio), chunk_size)]

def save_audio(audio: np.ndarray, sample_rate: int, output_path: str) -> bool:
    try:
        sf.write(output_path, audio, sample_rate)
        return True
    except Exception:
        return False
