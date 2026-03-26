#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║         AI RESUME BUILDER — AUTO FINE-TUNING PIPELINE               ║
║                      Master Run Script                               ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  This script orchestrates the ENTIRE fine-tuning pipeline:           ║
║                                                                      ║
║    Step 1: Generate synthetic training data                          ║
║    Step 2: Load and prepare the base model                           ║
║    Step 3: Fine-tune the model on your data                          ║
║    Step 4: Evaluate the trained model                                ║
║    Step 5: Run inference on a test example                           ║
║                                                                      ║
║  Usage:                                                              ║
║    python run_pipeline.py                          # Full pipeline   ║
║    python run_pipeline.py --step data              # Only gen data   ║
║    python run_pipeline.py --step train             # Only train      ║
║    python run_pipeline.py --step eval              # Only evaluate   ║
║    python run_pipeline.py --step infer             # Only inference  ║
║    python run_pipeline.py --num-samples 1000       # More data       ║
║    python run_pipeline.py --model google/flan-t5-large  # Bigger     ║
║    python run_pipeline.py --use-llm                # Claude-enhanced ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import argparse
import os
import sys
import time
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import PipelineConfig
from data_generator import SyntheticDataGenerator
from evaluator import ModelEvaluator, SimpleROUGE, ATSEvaluator


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════════╗
║           AI RESUME BUILDER — FINE-TUNING PIPELINE              ║
║                                                                  ║
║   Automatically fine-tune your own resume optimization model     ║
╚══════════════════════════════════════════════════════════════════╝
    """)


def step_generate_data(config: PipelineConfig, use_llm: bool = False) -> str:
    """Step 1: Generate synthetic training data."""
    print("\n" + "━"*60)
    print("  STEP 1: GENERATING TRAINING DATA")
    print("━"*60)
    
    generator = SyntheticDataGenerator(api_key=config.data.anthropic_api_key)
    
    data_path = generator.generate_dataset(
        num_samples=config.data.num_synthetic_samples,
        output_path=config.data.synthetic_data_path,
        use_llm=use_llm,
    )
    
    # Show a sample
    with open(data_path, 'r') as f:
        sample = json.loads(f.readline())
    
    print(f"\n  Sample source (first 200 chars):")
    print(f"  {sample['source'][:200]}...")
    print(f"\n  Sample target (first 200 chars):")
    print(f"  {sample['target'][:200]}...")
    
    return data_path


def step_train(config: PipelineConfig, data_path: str) -> dict:
    """Step 2+3: Load model and fine-tune."""
    print("\n" + "━"*60)
    print("  STEP 2: LOADING MODEL")
    print("━"*60)
    
    from trainer import ResumeFineTuner
    
    tuner = ResumeFineTuner(config)
    tuner.setup()
    
    print("\n" + "━"*60)
    print("  STEP 3: FINE-TUNING")
    print("━"*60)
    
    tuner.prepare_data(data_path)
    metrics = tuner.train()
    
    return metrics


def step_evaluate(config: PipelineConfig, data_path: str) -> dict:
    """Step 4: Evaluate the fine-tuned model."""
    print("\n" + "━"*60)
    print("  STEP 4: EVALUATING MODEL")
    print("━"*60)
    
    from trainer import ResumeFineTuner
    
    tuner = ResumeFineTuner.load_trained(
        config.model.output_dir,
        device=config.device,
    )
    
    evaluator = ModelEvaluator(model_generate_fn=tuner.generate)
    results = evaluator.evaluate_dataset(data_path, max_samples=30)
    
    # Save results
    eval_path = os.path.join(config.model.output_dir, "eval_results.json")
    evaluator.save_results(results, eval_path)
    
    return results


def step_inference(config: PipelineConfig):
    """Step 5: Run inference on a test example."""
    print("\n" + "━"*60)
    print("  STEP 5: TEST INFERENCE")
    print("━"*60)
    
    from trainer import ResumeFineTuner
    
    tuner = ResumeFineTuner.load_trained(
        config.model.output_dir,
        device=config.device,
    )
    
    # Test resume
    test_resume = """John Smith
john.smith@email.com | San Francisco, CA

Work Experience
Software Developer at TechCo (2021-Present)
- Worked on backend services
- Helped with database migrations
- Part of the team that built APIs

Junior Developer at StartupXYZ (2019-2021)
- Did frontend and backend work
- Fixed bugs and added features

Education
BS Computer Science, State University (2019)

Skills: Python, JavaScript, SQL"""

    test_jd = """Senior Software Engineer

We're looking for a Senior Software Engineer to build scalable microservices.

Requirements:
- 4+ years in Python, Go, or Java
- Experience with AWS, Docker, Kubernetes
- Strong SQL and NoSQL database skills
- REST API design and implementation
- CI/CD pipelines and DevOps practices
- Agile/Scrum methodology"""

    print("\n  Input resume (original):")
    print(f"  {test_resume[:200]}...")
    
    print("\n  Generating optimized resume...")
    start = time.time()
    result = tuner.generate(test_resume, test_jd)
    elapsed = time.time() - start
    
    print(f"\n  ✓ Generated in {elapsed:.1f}s")
    print(f"\n  {'='*50}")
    print(f"  OPTIMIZED RESUME OUTPUT:")
    print(f"  {'='*50}")
    print(result)
    
    # Compute ATS score
    ats = ATSEvaluator.evaluate(result, test_jd)
    print(f"\n  ATS Score: {ats['overall_ats']:.2%}")
    print(f"    Keywords: {ats['keyword_coverage']:.2%}")
    print(f"    Sections: {ats['section_score']:.2%}")
    print(f"    Verbs:    {ats['action_verb_score']:.2%}")
    print(f"    Metrics:  {ats['quantification_score']:.2%}")


def main():
    parser = argparse.ArgumentParser(
        description="AI Resume Builder — Auto Fine-Tuning Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py                              # Run full pipeline
  python run_pipeline.py --step data --num-samples 1000  # Generate 1000 samples
  python run_pipeline.py --step train --model google/flan-t5-large --epochs 5
  python run_pipeline.py --step eval                  # Evaluate trained model
  python run_pipeline.py --step infer                 # Test inference
  python run_pipeline.py --use-llm                    # Use Claude for data gen
        """,
    )
    
    parser.add_argument("--step", type=str, default="all",
                        choices=["all", "data", "train", "eval", "infer"],
                        help="Which pipeline step to run")
    parser.add_argument("--model", type=str, default="google/flan-t5-base",
                        help="Base model to fine-tune")
    parser.add_argument("--num-samples", type=int, default=500,
                        help="Number of synthetic training samples")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Training batch size")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--output-dir", type=str, default="./finetuned_resume_model",
                        help="Where to save the fine-tuned model")
    parser.add_argument("--use-llm", action="store_true",
                        help="Use Claude API for higher quality synthetic data")
    parser.add_argument("--use-8bit", action="store_true",
                        help="Use 8-bit quantization to save VRAM")
    parser.add_argument("--bf16", action="store_true",
                        help="Use bfloat16 instead of fp16 (for Ampere+ GPUs)")
    
    args = parser.parse_args()
    
    print_banner()
    
    # ── Build Config ──
    config = PipelineConfig()
    config.model.model_name = args.model
    config.model.output_dir = args.output_dir
    config.model.use_8bit = args.use_8bit
    config.training.num_epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.training.bf16 = args.bf16
    config.data.num_synthetic_samples = args.num_samples
    
    # Validate
    print("  Checking system configuration...")
    config.validate()
    
    data_path = config.data.synthetic_data_path
    
    # ── Run Steps ──
    start_time = time.time()
    
    if args.step in ("all", "data"):
        data_path = step_generate_data(config, use_llm=args.use_llm)
    
    if args.step in ("all", "train"):
        if not os.path.exists(data_path):
            print(f"  ❌ Training data not found at {data_path}")
            print(f"     Run with --step data first, or --step all")
            sys.exit(1)
        step_train(config, data_path)
    
    if args.step in ("all", "eval"):
        if not os.path.exists(config.model.output_dir):
            print(f"  ❌ Trained model not found at {config.model.output_dir}")
            print(f"     Run with --step train first, or --step all")
            sys.exit(1)
        step_evaluate(config, data_path)
    
    if args.step in ("all", "infer"):
        if not os.path.exists(config.model.output_dir):
            print(f"  ❌ Trained model not found at {config.model.output_dir}")
            sys.exit(1)
        step_inference(config)
    
    elapsed = time.time() - start_time
    print(f"\n  Total time: {elapsed/60:.1f} minutes")
    print(f"  Pipeline complete! ✓\n")


if __name__ == "__main__":
    main()
