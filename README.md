# CantoASR

CantoASR is a framework for improving Cantonese ASR using a collaborative ASR-LALM error correction strategy. This method integrates acoustic-prosodic cues and large language model (LALM) reasoning to address challenges such as Cantonese's six lexical tones, tone sandhi, and accent variations in low-resource settings.

## Project Structure

- **Baseline**: Contains the core model, API, data handling, and utility files for the baseline model.
- **InstructionFinetuning**: Scripts for constructing instruction datasets and fine-tuning the Qwen-Audio model.
- **NoiseInjection**: Scripts for augmenting training data with noise.
- **PitchPerturbation**: Scripts for pitch perturbation and pitch feature extraction.

## Key Features

- **Acoustic-Prosodic Feature Extraction**: Uses forced alignment to extract features like F0, slope, and duration.
- **Whisper-Large-V3 Fine-tuning**: Fine-tunes the Whisper model with LoRA to improve Cantonese ASR.
- **Qwen-Audio Instruction Fine-tuning**: Creates instruction datasets to fine-tune the model for correcting tone and accent errors.
- **Stage-wise Error Correction**: Filters high-confidence words and applies tone and accent correction during inference, with acoustic and semantic checks for validation.

## Article Link

For detailed information about CantoASR, please refer to the following paper:

[CantoASR: Prosody-Aware ASR-LALM Collaboration for Low-Resource Cantonese](https://cmsworkshops.com/ICASSP2026/Papers/Uploads/Proposals/PaperNum/11967/20250920070705_417611_11967.pdf)
