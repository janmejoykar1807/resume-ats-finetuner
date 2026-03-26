"""
╔══════════════════════════════════════════════════════════════════════╗
║            MODULE 3: MODEL EVALUATION & BENCHMARKING                ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  Evaluates the fine-tuned model on multiple dimensions:              ║
║  1. ROUGE scores (text overlap with reference)                       ║
║  2. ATS-specific metrics (keyword coverage, section structure)       ║
║  3. Quality checks (action verbs, quantification, formatting)        ║
║  4. Side-by-side comparison (before → after)                         ║
║                                                                      ║
║  BEGINNER TIP:                                                       ║
║  ROUGE (Recall-Oriented Understudy for Gisting Evaluation) is the   ║
║  standard metric for text generation. It measures how much of the    ║
║  reference text appears in the generated text.                       ║
║                                                                      ║
║  - ROUGE-1: single word overlap  ("Python" in both?)                 ║
║  - ROUGE-2: two-word phrase overlap ("machine learning" in both?)    ║
║  - ROUGE-L: longest common subsequence (structural similarity)       ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import re
import json
import os
from collections import Counter
from typing import List, Dict, Tuple


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ROUGE SCORER (standalone, no external dependency)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class SimpleROUGE:
    """
    Lightweight ROUGE implementation that doesn't need the `rouge_score` package.
    
    Computes ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
    """
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r'[a-zA-Z0-9]+', text.lower())
    
    @staticmethod
    def _ngrams(tokens: List[str], n: int) -> Counter:
        return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
    
    @staticmethod
    def _lcs_length(x: List[str], y: List[str]) -> int:
        """Longest Common Subsequence length (dynamic programming)."""
        m, n = len(x), len(y)
        if m == 0 or n == 0:
            return 0
        # Optimize memory: only keep two rows
        prev = [0] * (n + 1)
        curr = [0] * (n + 1)
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if x[i-1] == y[j-1]:
                    curr[j] = prev[j-1] + 1
                else:
                    curr[j] = max(curr[j-1], prev[j])
            prev, curr = curr, [0] * (n + 1)
        return prev[n]
    
    @classmethod
    def compute(cls, prediction: str, reference: str) -> Dict[str, float]:
        """
        Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
        
        Returns dict with keys: rouge1, rouge2, rougeL (all F1 scores 0-1)
        """
        pred_tokens = cls._tokenize(prediction)
        ref_tokens = cls._tokenize(reference)
        
        if not pred_tokens or not ref_tokens:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        
        scores = {}
        
        # ROUGE-1 (unigram overlap)
        pred_1 = cls._ngrams(pred_tokens, 1)
        ref_1 = cls._ngrams(ref_tokens, 1)
        scores["rouge1"] = cls._f1(pred_1, ref_1)
        
        # ROUGE-2 (bigram overlap)
        pred_2 = cls._ngrams(pred_tokens, 2)
        ref_2 = cls._ngrams(ref_tokens, 2)
        scores["rouge2"] = cls._f1(pred_2, ref_2)
        
        # ROUGE-L (longest common subsequence)
        lcs = cls._lcs_length(pred_tokens[:500], ref_tokens[:500])  # Cap for performance
        precision = lcs / len(pred_tokens) if pred_tokens else 0
        recall = lcs / len(ref_tokens) if ref_tokens else 0
        scores["rougeL"] = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
        
        return {k: round(v, 4) for k, v in scores.items()}
    
    @staticmethod
    def _f1(pred_ngrams: Counter, ref_ngrams: Counter) -> float:
        """Compute F1 from two Counter objects."""
        overlap = sum((pred_ngrams & ref_ngrams).values())
        precision = overlap / sum(pred_ngrams.values()) if sum(pred_ngrams.values()) > 0 else 0
        recall = overlap / sum(ref_ngrams.values()) if sum(ref_ngrams.values()) > 0 else 0
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ATS-SPECIFIC EVALUATION METRICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ATSEvaluator:
    """
    ATS-specific metrics for evaluating generated resumes.
    
    These metrics are DOMAIN-SPECIFIC — they measure things that
    generic NLP metrics (ROUGE) don't capture:
    - Does the resume have the right sections?
    - Does it use action verbs?
    - Does it include numbers/metrics?
    - Does it match the JD's keywords?
    """
    
    REQUIRED_SECTIONS = ["summary", "experience", "education", "skills"]
    
    ACTION_VERBS = {
        "led", "developed", "implemented", "designed", "managed", "optimized",
        "spearheaded", "orchestrated", "delivered", "built", "launched", "drove",
        "achieved", "streamlined", "automated", "transformed", "scaled",
        "pioneered", "established", "revamped", "architected", "mentored",
        "created", "increased", "reduced", "generated", "negotiated",
    }
    
    SECTION_PATTERNS = {
        "summary": r"(?i)(professional\s*summary|summary|objective|profile)",
        "experience": r"(?i)(experience|work\s*experience|employment)",
        "education": r"(?i)(education|academic|qualifications)",
        "skills": r"(?i)(skills|technical\s*skills|competencies)",
        "certifications": r"(?i)(certifications?|licenses?)",
        "projects": r"(?i)(projects?|portfolio)",
    }
    
    @classmethod
    def evaluate(cls, generated_resume: str, jd_text: str) -> Dict[str, float]:
        """
        Compute ATS-specific scores.
        
        Returns:
            {
                'section_score': float (0-1),
                'keyword_coverage': float (0-1),
                'action_verb_score': float (0-1),
                'quantification_score': float (0-1),
                'format_score': float (0-1),
                'overall_ats': float (0-1),
            }
        """
        scores = {}
        
        # 1. Section Detection
        found_sections = 0
        for section in cls.REQUIRED_SECTIONS:
            pattern = cls.SECTION_PATTERNS.get(section, "")
            if pattern and re.search(pattern, generated_resume):
                found_sections += 1
        scores['section_score'] = found_sections / len(cls.REQUIRED_SECTIONS)
        
        # 2. Keyword Coverage (how many JD keywords appear in resume)
        stop_words = {"the","a","an","is","are","was","were","be","been","have","has",
                     "do","does","did","will","would","and","but","or","for","in","on",
                     "at","to","from","by","with","of","up","this","that","it","we","you",
                     "they","our","your","their","not","no","all","can","so","as","if"}
        
        jd_words = set(re.findall(r'[a-z]{3,}', jd_text.lower())) - stop_words
        resume_words = set(re.findall(r'[a-z]{3,}', generated_resume.lower()))
        
        if jd_words:
            scores['keyword_coverage'] = len(jd_words & resume_words) / len(jd_words)
        else:
            scores['keyword_coverage'] = 0.0
        
        # 3. Action Verb Usage
        resume_lower = generated_resume.lower()
        first_words_of_bullets = re.findall(r'(?:^|\n)\s*[-•*]\s*(\w+)', resume_lower)
        action_count = sum(1 for w in first_words_of_bullets if w in cls.ACTION_VERBS)
        if first_words_of_bullets:
            scores['action_verb_score'] = min(1.0, action_count / max(len(first_words_of_bullets), 1))
        else:
            # Check if action verbs appear anywhere
            verb_count = sum(1 for v in cls.ACTION_VERBS if v in resume_lower)
            scores['action_verb_score'] = min(1.0, verb_count / 10)
        
        # 4. Quantification (numbers, percentages, dollar amounts)
        quant_patterns = [r'\d+\s*%', r'\$[\d,.]+', r'\d+\s*\+', r'\d+[KkMm]\b']
        quant_count = sum(len(re.findall(p, generated_resume)) for p in quant_patterns)
        scores['quantification_score'] = min(1.0, quant_count / 6)  # ~6 metrics expected
        
        # 5. Format Score
        format_score = 1.0
        if not re.search(r'\d{4}', generated_resume):
            format_score -= 0.2  # No dates
        if len(generated_resume.split()) < 150:
            format_score -= 0.2  # Too short
        if len(generated_resume.split()) > 1500:
            format_score -= 0.1  # Too long
        if re.search(r'\[image\]|\[table\]', generated_resume, re.I):
            format_score -= 0.3  # Contains non-ATS elements
        scores['format_score'] = max(0, format_score)
        
        # Overall (weighted)
        scores['overall_ats'] = (
            scores['section_score'] * 0.20 +
            scores['keyword_coverage'] * 0.35 +
            scores['action_verb_score'] * 0.15 +
            scores['quantification_score'] * 0.15 +
            scores['format_score'] * 0.15
        )
        
        return {k: round(v, 4) for k, v in scores.items()}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FULL EVALUATION PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ModelEvaluator:
    """
    Runs comprehensive evaluation on the fine-tuned model.
    
    Generates predictions for a held-out test set and computes:
    - ROUGE scores (generic text quality)
    - ATS scores (domain-specific quality)
    - Aggregate statistics
    """
    
    def __init__(self, model_generate_fn):
        """
        Args:
            model_generate_fn: A function that takes (resume, jd) → optimized_resume
        """
        self.generate_fn = model_generate_fn
    
    def evaluate_dataset(self, test_data_path: str, max_samples: int = 50) -> Dict:
        """
        Evaluate model on a test dataset.
        
        Args:
            test_data_path: Path to JSONL with {"source": ..., "target": ...}
            max_samples: Maximum number of samples to evaluate
            
        Returns:
            {
                'rouge_avg': {rouge1, rouge2, rougeL},
                'ats_avg': {section_score, keyword_coverage, ...},
                'num_samples': int,
                'per_sample': [detailed results per sample],
            }
        """
        # Load test data
        samples = []
        with open(test_data_path, 'r') as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))
        
        # Use only last N samples (since we split train/eval from the front)
        samples = samples[-max_samples:]
        
        print(f"\n  Evaluating on {len(samples)} test samples...")
        
        rouge_scores = []
        ats_scores = []
        per_sample = []
        
        for i, sample in enumerate(samples):
            # Extract resume and JD from the source
            source = sample["source"]
            reference = sample["target"]
            
            # Extract JD portion from source
            jd_match = re.search(r'JOB DESCRIPTION:\n(.*?)\n\nOPTIMIZED RESUME:', source, re.DOTALL)
            jd_text = jd_match.group(1) if jd_match else ""
            
            # Extract resume portion from source
            resume_match = re.search(r'RESUME:\n(.*?)\n\nJOB DESCRIPTION:', source, re.DOTALL)
            resume_text = resume_match.group(1) if resume_match else ""
            
            # Generate prediction
            try:
                prediction = self.generate_fn(resume_text, jd_text)
            except Exception as e:
                print(f"    ⚠ Sample {i+1} failed: {e}")
                continue
            
            # Compute ROUGE
            rouge = SimpleROUGE.compute(prediction, reference)
            rouge_scores.append(rouge)
            
            # Compute ATS metrics
            ats = ATSEvaluator.evaluate(prediction, jd_text)
            ats_scores.append(ats)
            
            per_sample.append({
                "index": i,
                "rouge": rouge,
                "ats": ats,
                "prediction_length": len(prediction.split()),
                "reference_length": len(reference.split()),
            })
            
            if (i + 1) % 10 == 0:
                print(f"    {i+1}/{len(samples)} evaluated")
        
        # Aggregate
        rouge_avg = {}
        for key in ["rouge1", "rouge2", "rougeL"]:
            values = [s[key] for s in rouge_scores]
            rouge_avg[key] = round(sum(values) / len(values), 4) if values else 0
        
        ats_avg = {}
        for key in ["section_score", "keyword_coverage", "action_verb_score",
                     "quantification_score", "format_score", "overall_ats"]:
            values = [s[key] for s in ats_scores]
            ats_avg[key] = round(sum(values) / len(values), 4) if values else 0
        
        results = {
            "rouge_avg": rouge_avg,
            "ats_avg": ats_avg,
            "num_samples": len(rouge_scores),
            "per_sample": per_sample,
        }
        
        # Print summary
        cls = self.__class__
        print(f"\n  {'='*50}")
        print(f"  EVALUATION RESULTS ({len(rouge_scores)} samples)")
        print(f"  {'='*50}")
        print(f"\n  ROUGE Scores:")
        print(f"    ROUGE-1: {rouge_avg['rouge1']:.4f}")
        print(f"    ROUGE-2: {rouge_avg['rouge2']:.4f}")
        print(f"    ROUGE-L: {rouge_avg['rougeL']:.4f}")
        print(f"\n  ATS Scores:")
        print(f"    Section Structure: {ats_avg['section_score']:.4f}")
        print(f"    Keyword Coverage:  {ats_avg['keyword_coverage']:.4f}")
        print(f"    Action Verbs:      {ats_avg['action_verb_score']:.4f}")
        print(f"    Quantification:    {ats_avg['quantification_score']:.4f}")
        print(f"    Format:            {ats_avg['format_score']:.4f}")
        print(f"    ─────────────────────────────")
        print(f"    Overall ATS:       {ats_avg['overall_ats']:.4f}")
        print(f"  {'='*50}")
        
        return results
    
    def save_results(self, results: Dict, output_path: str):
        """Save evaluation results to JSON."""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  ✓ Results saved to {output_path}")
