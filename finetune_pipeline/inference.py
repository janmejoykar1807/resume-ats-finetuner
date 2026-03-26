#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║         MODULE 4: STANDALONE INFERENCE — Use Your Trained Model      ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  After fine-tuning, use this script to optimize resumes with YOUR    ║
║  custom model — no API key needed, runs 100% locally.                ║
║                                                                      ║
║  Usage:                                                              ║
║    python inference.py                            # Interactive       ║
║    python inference.py --model ./finetuned_resume_model               ║
║    python inference.py --resume my_resume.txt --jd job.txt            ║
║    python inference.py --resume resume.txt --jd job.txt --docx out    ║
║                                                                      ║
║  WHAT THIS DOES:                                                     ║
║  1. Loads your fine-tuned FLAN-T5 model from disk                    ║
║  2. Takes resume + JD as input                                       ║
║  3. Generates an ATS-optimized resume                                ║
║  4. Computes ATS score                                               ║
║  5. Optionally exports to .docx                                      ║
║                                                                      ║
║  The model runs entirely on your local machine — no internet needed!  ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluator import ATSEvaluator


def read_file_or_input(file_path: str = None, prompt: str = "") -> str:
    """Read from file if provided, otherwise interactive input."""
    if file_path and os.path.exists(file_path):
        with open(file_path, 'r') as f:
            return f.read()
    
    print(prompt)
    print("  (Paste text, then type END on a new line)\n")
    lines = []
    while True:
        try:
            line = input()
            if line.strip().upper() == 'END':
                break
            lines.append(line)
        except EOFError:
            break
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description="Resume Optimizer — Local Inference")
    parser.add_argument("--model", type=str, default="./finetuned_resume_model",
                        help="Path to fine-tuned model directory")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to resume text file")
    parser.add_argument("--jd", type=str, default=None,
                        help="Path to job description text file")
    parser.add_argument("--docx", type=str, default=None,
                        help="Output .docx file path (optional)")
    parser.add_argument("--beams", type=int, default=4,
                        help="Beam search width (higher = better but slower)")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: auto, cuda, cpu, mps")
    args = parser.parse_args()
    
    print("""
╔══════════════════════════════════════════════════════════════╗
║          RESUME OPTIMIZER — Local Model Inference            ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # ── Load Model ──
    print(f"  Loading model from: {args.model}")
    
    from trainer import ResumeFineTuner
    tuner = ResumeFineTuner.load_trained(args.model, device=args.device)
    
    # ── Get Input ──
    resume_text = read_file_or_input(args.resume, "📄 Paste your resume:")
    if not resume_text.strip():
        print("  ❌ No resume provided.")
        return
    
    jd_text = read_file_or_input(args.jd, "\n🎯 Paste the job description:")
    if not jd_text.strip():
        print("  ❌ No job description provided.")
        return
    
    # ── Generate ──
    print("\n  Generating optimized resume...")
    start = time.time()
    optimized = tuner.generate(resume_text, jd_text, num_beams=args.beams)
    elapsed = time.time() - start
    
    print(f"  ✓ Generated in {elapsed:.1f}s ({len(optimized.split())} words)")
    
    # ── Score ──
    ats = ATSEvaluator.evaluate(optimized, jd_text)
    
    # ── Output ──
    print(f"\n{'='*60}")
    print(f"  OPTIMIZED RESUME")
    print(f"{'='*60}")
    print(optimized)
    
    print(f"\n{'='*60}")
    print(f"  ATS SCORE: {ats['overall_ats']:.0%}")
    print(f"{'='*60}")
    print(f"  Keyword Coverage:  {ats['keyword_coverage']:.0%}")
    print(f"  Section Structure: {ats['section_score']:.0%}")
    print(f"  Action Verbs:      {ats['action_verb_score']:.0%}")
    print(f"  Quantification:    {ats['quantification_score']:.0%}")
    print(f"  Format Quality:    {ats['format_score']:.0%}")
    
    # ── DOCX Export ──
    if args.docx:
        try:
            # Import from the original resume_builder if available
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
            from resume_builder import DOCXExporter
            
            exporter = DOCXExporter()
            path = exporter.export(optimized, args.docx)
            print(f"\n  📄 Exported to: {path}")
        except ImportError:
            # Fallback: save as text
            txt_path = args.docx.replace('.docx', '.txt')
            with open(txt_path, 'w') as f:
                f.write(optimized)
            print(f"\n  📝 Saved as text: {txt_path}")
            print(f"     (Install python-docx for DOCX export)")
    
    # Save text output
    output_txt = os.path.join(os.path.dirname(args.model), "last_output.txt")
    with open(output_txt, 'w') as f:
        f.write(optimized)
    print(f"\n  📝 Text saved to: {output_txt}")
    print(f"\n  Done! ✓\n")


if __name__ == "__main__":
    main()
