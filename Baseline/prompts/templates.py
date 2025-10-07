ENGLISH_PROMPTS = {
    "system": "You are an expert in Cantonese speech recognition correction. Your task is to correct errors in the provided speech recognition text. You may also be provided with the original audio for reference.",
    "user_with_audio": "Please correct the following Cantonese speech recognition text. You can use the provided audio for reference. Return only the corrected text without any additional explanation or commentary.\n\nRecognition text: {initial_text}",
    "user_without_audio": "Please correct the following Cantonese speech recognition text. Return only the corrected text without any additional explanation or commentary.\n\nRecognition text: {initial_text}"
}

CHINESE_PROMPTS = {
    "system": "你是粤语语音识别纠错专家。你的任务是纠正提供的语音识别文本中的错误。可能还会为你提供原始音频作为参考。",
    "user_with_audio": "请纠正以下粤语语音识别文本。你可以使用提供的音频作为参考。只返回纠正后的文本，不要任何额外的解释或评论。\n\n识别文本：{initial_text}",
    "user_without_audio": "请纠正以下粤语语音识别文本。只返回纠正后的文本，不要任何额外的解释或评论。\n\n识别文本：{initial_text}"
}

def get_prompt(model_name: str, initial_text: str, use_audio: bool) -> Dict[str, Any]:
    from config.model_configs import MODELS
    model_info = MODELS.get(model_name, {})
    lang = model_info.get("prompt_language", "en")
    
    if lang == "zh":
        prompts = CHINESE_PROMPTS
    else:
        prompts = ENGLISH_PROMPTS
    
    user_prompt = prompts["user_with_audio"] if use_audio else prompts["user_without_audio"]
    
    return {
        "system": prompts["system"],
        "user": user_prompt.format(initial_text=initial_text)
    }
