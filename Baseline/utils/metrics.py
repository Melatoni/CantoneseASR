import jiwer
from typing import List, Tuple

def calculate_cer(reference: str, hypothesis: str) -> float:
    if not reference or not hypothesis:
        return 1.0
    
    transformation = jiwer.Compose([
        jiwer.RemovePunctuation(),
        jiwer.ToLowerCase()
    ])
    
    reference_transformed = transformation(reference)
    hypothesis_transformed = transformation(hypothesis)
    
    if not reference_transformed or not hypothesis_transformed:
        return 1.0
    
    return jiwer.cer(reference_transformed, hypothesis_transformed)

def calculate_wer(reference: str, hypothesis: str) -> float:
    if not reference or not hypothesis:
        return 1.0
    
    transformation = jiwer.Compose([
        jiwer.RemovePunctuation(),
        jiwer.ToLowerCase()
    ])
    
    reference_transformed = transformation(reference)
    hypothesis_transformed = transformation(hypothesis)
    
    if not reference_transformed or not hypothesis_transformed:
        return 1.0
    
    return jiwer.wer(reference_transformed, hypothesis_transformed)

def calculate_batch_cer(references: List[str], hypotheses: List[str]) -> Tuple[float, List[float]]:
    if len(references) != len(hypotheses):
        raise ValueError("References and hypotheses must have the same length")
    
    cer_values = [calculate_cer(ref, hyp) for ref, hyp in zip(references, hypotheses)]
    avg_cer = sum(cer_values) / len(cer_values)
    
    return avg_cer, cer_values
