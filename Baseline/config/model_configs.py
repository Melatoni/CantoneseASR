from config.settings import settings

MODELS = {
    "ChatGPT-4o": {
        "type": "api",
        "api_key": settings.OPENAI_API_KEY,
        "model_name": "gpt-4o",
        "use_audio": True,
        "prompt_language": "en",
        "asr_index": 2
    },
    "LLaMA-3-8B": {
        "type": "huggingface",
        "model_name": "meta-llama/Llama-3-8B-Instruct",
        "tokenizer_name": "meta-llama/Llama-3-8B-Instruct",
        "use_audio": False,
        "prompt_language": "en",
        "asr_index": 3
    },
    "Gemini-2.5-Pro": {
        "type": "api",
        "api_key": settings.GEMINI_API_KEY,
        "model_name": "gemini-2.5-pro",
        "use_audio": True,
        "prompt_language": "en",
        "asr_index": 4
    },
    "SALMONN-7B": {
        "type": "huggingface",
        "model_name": "salmonn/SALMONN-7B",
        "tokenizer_name": "salmonn/SALMONN-7B",
        "use_audio": True,
        "prompt_language": "en",
        "asr_index": 5
    },
    "Qwen2-Audio-7B": {
        "type": "huggingface",
        "model_name": "Qwen/Qwen2-Audio-7B",
        "tokenizer_name": "Qwen/Qwen2-Audio-7B",
        "processor_name": "Qwen/Qwen2-Audio-7B",
        "use_audio": True,
        "prompt_language": "zh",
        "asr_index": 6
    },
    "DeSTA2.5-Audio": {
        "type": "huggingface",
        "model_name": "chendazhong/DeSTA2.5-Audio",
        "tokenizer_name": "chendazhong/DeSTA2.5-Audio",
        "use_audio": True,
        "prompt_language": "zh",
        "asr_index": 7
    },
    "openAI-oss": {
        "type": "huggingface",
        "model_name": "openai/gpt-oss",
        "tokenizer_name": "openai/gpt-oss",
        "use_audio": False,
        "prompt_language": "en",
        "asr_index": 8
    }
}

ALL_MODEL_NAMES = list(MODELS.keys())
AUDIO_MODEL_NAMES = [name for name, cfg in MODELS.items() if cfg["use_audio"]]
TEXT_ONLY_MODEL_NAMES = [name for name, cfg in MODELS.items() if not cfg["use_audio"]]
