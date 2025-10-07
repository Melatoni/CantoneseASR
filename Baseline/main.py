import os
import time
import argparse
from services.experiment import run_experiment
from config.settings import settings
from utils.logger import setup_logger

logger = setup_logger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Run ASR correction experiment")
    parser.add_argument(
        "--data-path", 
        type=str, 
        default=settings.DEFAULT_DATA_PATH,
        help="Path to the data file"
    )
    parser.add_argument(
        "--strategy", 
        type=int, 
        choices=[1, 5, 10],
        default=1,
        help="Decoding strategy (1, 5, or 10 best)"
    )
    parser.add_argument(
        "--models", 
        type=str, 
        nargs="+",
        help="List of models to use"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        help="Output file path"
    )
    
    args = parser.parse_args()
    
    logger.info(f"Starting experiment with data: {args.data_path}, strategy: {args.strategy}-best")
    
    def progress_callback(progress):
        logger.info(f"Progress: {progress:.1f}%")
    
    results = run_experiment(
        data_path=args.data_path,
        decoding_strategy=args.strategy,
        model_names=args.models,
        progress_callback=progress_callback
    )
    
    output_path = args.output or os.path.join(
        settings.RESULTS_DIR, 
        f"results_{args.strategy}best_{int(time.time())}.json"
    )
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        import json
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Results saved to {output_path}")

if __name__ == "__main__":
    main()
