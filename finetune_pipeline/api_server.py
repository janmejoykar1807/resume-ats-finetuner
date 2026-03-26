#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║         AI RESUME OPTIMIZER — FastAPI Server                        ║
║         Plug your fine-tuned model into n8n, Zapier, or any app    ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  Endpoints:                                                          ║
║    POST /optimize          → Optimize a resume for a JD              ║
║    POST /score             → Score a resume against a JD (no rewrite)║
║    POST /analyze-jd        → Extract keywords/requirements from JD   ║
║    POST /compare           → Before/after comparison with scores     ║
║    GET  /health            → Health check for n8n/monitoring         ║
║    GET  /model-info        → Model metadata                         ║
║                                                                      ║
║  Start:                                                              ║
║    python api_server.py                                              ║
║    # or: uvicorn api_server:app --host 0.0.0.0 --port 8000         ║
║                                                                      ║
║  Then in n8n, use an HTTP Request node pointing to:                  ║
║    http://localhost:8000/optimize                                     ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import re
import time
import logging
from typing import Optional, List, Dict
from collections import Counter
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MODEL_DIR = os.environ.get("MODEL_DIR", "./finetuned_resume_model")
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
MAX_SOURCE_LEN = int(os.environ.get("MAX_SOURCE_LEN", "1024"))
MAX_TARGET_LEN = int(os.environ.get("MAX_TARGET_LEN", "768"))
NUM_BEAMS = int(os.environ.get("NUM_BEAMS", "4"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("resume-api")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# REQUEST / RESPONSE SCHEMAS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class OptimizeRequest(BaseModel):
    """Input for the /optimize endpoint."""
    resume: str = Field(..., description="The candidate's current resume text")
    job_description: str = Field(..., description="The target job description text")
    num_beams: Optional[int] = Field(None, description="Beam search width (default: 4, higher = better but slower)")
    
    model_config = {"json_schema_extra": {
        "examples": [{
            "resume": "John Smith\njohn@email.com\n\nExperience\nDeveloper at TechCo (2021-Present)\n- Worked on backend services\n- Helped with databases\n\nSkills: Python, SQL",
            "job_description": "Senior Software Engineer\nRequirements: Python, AWS, Docker, Kubernetes, 5+ years experience",
        }]
    }}

class ATSScore(BaseModel):
    """ATS scoring breakdown."""
    overall: float = Field(..., description="Overall ATS score 0-1")
    keyword_coverage: float = Field(..., description="% of JD keywords found in resume")
    section_structure: float = Field(..., description="Standard ATS sections present")
    action_verbs: float = Field(..., description="Strong opening verbs on bullets")
    quantification: float = Field(..., description="Numbers, metrics, percentages present")
    format_quality: float = Field(..., description="ATS-parseable formatting")

class OptimizeResponse(BaseModel):
    """Output from the /optimize endpoint."""
    optimized_resume: str = Field(..., description="The ATS-optimized resume text")
    ats_score: ATSScore = Field(..., description="ATS score breakdown for the optimized resume")
    generation_time_seconds: float
    word_count: int
    model_used: str

class ScoreRequest(BaseModel):
    """Input for the /score endpoint."""
    resume: str = Field(..., description="Resume text to score")
    job_description: str = Field(..., description="JD to score against")

class ScoreResponse(BaseModel):
    """Output from the /score endpoint."""
    ats_score: ATSScore
    matched_keywords: List[str]
    missing_keywords: List[str]
    recommendations: List[str]

class AnalyzeJDRequest(BaseModel):
    """Input for the /analyze-jd endpoint."""
    job_description: str

class AnalyzeJDResponse(BaseModel):
    """Output from the /analyze-jd endpoint."""
    title: str
    keywords: List[str]
    hard_skills: List[str]
    soft_skills: List[str]
    experience_years: Optional[int]
    education: List[str]

class CompareRequest(BaseModel):
    """Input for the /compare endpoint."""
    resume: str
    job_description: str
    num_beams: Optional[int] = None

class CompareResponse(BaseModel):
    """Side-by-side before/after comparison."""
    original_score: ATSScore
    optimized_resume: str
    optimized_score: ATSScore
    score_improvement: float
    generation_time_seconds: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    uptime_seconds: float

class ModelInfoResponse(BaseModel):
    model_dir: str
    model_name: str
    device: str
    max_source_length: int
    max_target_length: int
    default_beams: int
    total_parameters: int


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ATS SCORING ENGINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

STOP_WORDS = {
    "the","a","an","is","are","was","were","be","been","have","has","do","does",
    "did","will","would","and","but","or","for","in","on","at","to","from","by",
    "with","of","this","that","it","you","we","they","not","no","all","can","so",
    "as","if","our","your","their","its","up","out","into","also","about","which",
    "who","when","where","than","more","some","such","any","each","other","very",
}

ACTION_VERBS = {
    "led","developed","implemented","designed","managed","optimized","spearheaded",
    "orchestrated","delivered","built","launched","drove","achieved","streamlined",
    "automated","transformed","scaled","pioneered","established","architected",
    "mentored","created","increased","reduced","generated","negotiated","revamped",
}

def compute_ats_score(resume_text: str, jd_text: str) -> dict:
    """Compute ATS scores for a resume against a JD."""
    scores = {}
    
    # 1. Section detection
    section_patterns = {
        "summary": r"(?i)(professional\s*summary|summary|profile|objective)",
        "experience": r"(?i)(experience|work\s*experience|employment)",
        "education": r"(?i)(education|academic|qualifications|degree)",
        "skills": r"(?i)(skills|technical\s*skills|competencies|technologies)",
    }
    found = sum(1 for p in section_patterns.values() if re.search(p, resume_text))
    scores["section_structure"] = round(found / len(section_patterns), 4)
    
    # 2. Keyword coverage
    jd_words = set(re.findall(r'[a-z]{3,}', jd_text.lower())) - STOP_WORDS
    resume_words = set(re.findall(r'[a-z]{3,}', resume_text.lower()))
    matched = jd_words & resume_words
    missing = jd_words - resume_words
    scores["keyword_coverage"] = round(len(matched) / max(len(jd_words), 1), 4)
    
    # 3. Action verbs
    bullet_words = re.findall(r'(?:^|\n)\s*[-•*]\s*(\w+)', resume_text.lower())
    verb_ct = sum(1 for w in bullet_words if w in ACTION_VERBS)
    scores["action_verbs"] = round(min(1.0, verb_ct / max(len(bullet_words), 1)), 4) if bullet_words else round(min(1.0, sum(1 for v in ACTION_VERBS if v in resume_text.lower()) / 10), 4)
    
    # 4. Quantification
    quant = len(re.findall(r'\d+\s*%|\$[\d,.]+|\d+[KkMm]\b|\d+\+', resume_text))
    scores["quantification"] = round(min(1.0, quant / 6), 4)
    
    # 5. Format
    fmt = 1.0
    if not re.search(r'\d{4}', resume_text): fmt -= 0.2
    if len(resume_text.split()) < 150: fmt -= 0.2
    if len(resume_text.split()) > 1500: fmt -= 0.1
    scores["format_quality"] = round(max(0, fmt), 4)
    
    # Overall
    scores["overall"] = round(
        scores["section_structure"] * 0.20 +
        scores["keyword_coverage"] * 0.35 +
        scores["action_verbs"] * 0.15 +
        scores["quantification"] * 0.15 +
        scores["format_quality"] * 0.15, 4
    )
    
    return scores, sorted(matched), sorted(missing)


def analyze_jd(jd_text: str) -> dict:
    """Extract structured info from a job description."""
    # Title (first meaningful line)
    title = "Unknown Position"
    for line in jd_text.strip().split('\n')[:5]:
        s = line.strip()
        if 5 < len(s) < 100 and not s.startswith('http'):
            title = s
            break
    
    # Keywords by frequency
    words = re.findall(r'[a-zA-Z][a-zA-Z+#.-]*[a-zA-Z+#]|[a-zA-Z]{3,}', jd_text.lower())
    filtered = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    keyword_freq = Counter(filtered).most_common(30)
    
    # Experience years
    exp_years = None
    for pattern in [r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)', r'(?:minimum|at least)\s*(\d+)\s*(?:years?|yrs?)']:
        m = re.search(pattern, jd_text, re.IGNORECASE)
        if m:
            exp_years = int(m.group(1))
            break
    
    # Education
    edu = list(set(re.findall(r"(?:bachelor'?s?|master'?s?|mba|phd|b\.?s\.?|m\.?s\.?)\s*(?:degree)?\s*(?:in\s+[a-zA-Z\s,]+)?", jd_text, re.IGNORECASE)))[:5]
    
    # Skills
    soft_kw = {"communication","leadership","teamwork","problem-solving","collaboration","analytical","creativity","adaptability","mentoring","negotiation"}
    hard_skills = [w for w, _ in keyword_freq if w.lower() not in soft_kw][:20]
    soft_skills = [w for w, _ in keyword_freq if w.lower() in soft_kw][:5]
    
    return {
        "title": title,
        "keywords": [w for w, _ in keyword_freq],
        "hard_skills": hard_skills,
        "soft_skills": soft_skills,
        "experience_years": exp_years,
        "education": [e.strip() for e in edu],
    }


def generate_recommendations(scores: dict, missing_kw: list) -> list:
    """Generate actionable recommendations based on scores."""
    recs = []
    if scores["keyword_coverage"] < 0.5:
        top_missing = missing_kw[:5]
        if top_missing:
            recs.append(f"Add these missing JD keywords: {', '.join(top_missing)}")
    if scores["section_structure"] < 1.0:
        recs.append("Add missing ATS sections (SUMMARY, EXPERIENCE, EDUCATION, SKILLS)")
    if scores["action_verbs"] < 0.5:
        recs.append("Start more bullets with strong verbs: Led, Built, Drove, Optimized, Delivered")
    if scores["quantification"] < 0.5:
        recs.append("Add more metrics: percentages, dollar amounts, user counts, time saved")
    if scores["format_quality"] < 0.8:
        recs.append("Ensure dates are present and resume has sufficient detail (300+ words)")
    if not recs:
        recs.append("Resume looks strong — fine-tune keyword placement for maximum impact")
    return recs


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODEL LOADING (runs once at startup)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

model = None
tokenizer = None
device = "cpu"
start_time = time.time()
model_name = ""

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, release on shutdown."""
    global model, tokenizer, device, model_name
    
    logger.info(f"Loading model from: {MODEL_DIR}")
    
    if not os.path.exists(MODEL_DIR):
        logger.error(f"Model directory not found: {MODEL_DIR}")
        logger.error("Train a model first with: python run_pipeline.py")
        logger.error("Or set MODEL_DIR env var to your model path")
        sys.exit(1)
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
    
    # Device selection
    if torch.cuda.is_available():
        device = "cuda"
        model = model.to(device)
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = "mps"
        model = model.to(device)
    else:
        device = "cpu"
    
    model.eval()
    
    total_params = sum(p.numel() for p in model.parameters())
    model_name = MODEL_DIR.rstrip("/").split("/")[-1]
    
    logger.info(f"Model loaded: {total_params/1e6:.1f}M params on {device}")
    logger.info(f"Server ready at http://{HOST}:{PORT}")
    logger.info(f"API docs at http://{HOST}:{PORT}/docs")
    
    yield  # Server runs
    
    logger.info("Shutting down, releasing model...")
    del model, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FASTAPI APP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

app = FastAPI(
    title="AI Resume Optimizer API",
    description="Fine-tuned FLAN-T5 model for ATS resume optimization. Plug into n8n, Zapier, or any HTTP client.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow n8n and any local frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def generate_optimized(resume_text: str, jd_text: str, beams: int = None) -> tuple:
    """Run the model to generate an optimized resume."""
    source = (
        "Optimize this resume for ATS compatibility with the given job description. "
        "Use strong action verbs, quantify achievements, integrate relevant keywords, "
        "and structure with standard ATS section headers.\n\n"
        f"RESUME:\n{resume_text}\n\n"
        f"JOB DESCRIPTION:\n{jd_text}\n\n"
        "OPTIMIZED RESUME:"
    )
    
    inputs = tokenizer(
        source,
        max_length=MAX_SOURCE_LEN,
        truncation=True,
        return_tensors="pt",
    )
    if device != "cpu":
        inputs = {k: v.to(device) for k, v in inputs.items()}
    
    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=MAX_TARGET_LEN,
            num_beams=beams or NUM_BEAMS,
            length_penalty=1.0,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    elapsed = time.time() - start
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return result, elapsed


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ENDPOINTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.post("/optimize", response_model=OptimizeResponse, tags=["Core"])
async def optimize_resume(req: OptimizeRequest):
    """
    Optimize a resume for ATS compatibility with a given job description.
    
    This is the main endpoint — send your resume + JD, get back an 
    ATS-optimized resume with scores.
    
    **n8n usage:** HTTP Request node → POST → http://localhost:8000/optimize
    """
    if not req.resume.strip() or not req.job_description.strip():
        raise HTTPException(400, "Both resume and job_description are required")
    
    optimized, gen_time = generate_optimized(req.resume, req.job_description, req.num_beams)
    scores, _, _ = compute_ats_score(optimized, req.job_description)
    
    return OptimizeResponse(
        optimized_resume=optimized,
        ats_score=ATSScore(**scores),
        generation_time_seconds=round(gen_time, 2),
        word_count=len(optimized.split()),
        model_used=model_name,
    )


@app.post("/score", response_model=ScoreResponse, tags=["Core"])
async def score_resume(req: ScoreRequest):
    """
    Score a resume against a JD without rewriting it.
    
    Returns ATS score breakdown, matched/missing keywords, 
    and actionable recommendations.
    """
    if not req.resume.strip() or not req.job_description.strip():
        raise HTTPException(400, "Both resume and job_description are required")
    
    scores, matched, missing = compute_ats_score(req.resume, req.job_description)
    recs = generate_recommendations(scores, missing)
    
    return ScoreResponse(
        ats_score=ATSScore(**scores),
        matched_keywords=matched[:30],
        missing_keywords=missing[:20],
        recommendations=recs,
    )


@app.post("/analyze-jd", response_model=AnalyzeJDResponse, tags=["Analysis"])
async def analyze_job_description(req: AnalyzeJDRequest):
    """
    Extract keywords, skills, and requirements from a job description.
    
    Useful for understanding what a JD is looking for before optimizing.
    """
    if not req.job_description.strip():
        raise HTTPException(400, "job_description is required")
    
    analysis = analyze_jd(req.job_description)
    return AnalyzeJDResponse(**analysis)


@app.post("/compare", response_model=CompareResponse, tags=["Core"])
async def compare_before_after(req: CompareRequest):
    """
    Full before/after comparison: scores the original, generates 
    an optimized version, scores that, and returns the improvement.
    
    **Best endpoint for n8n dashboards** — gives you everything in one call.
    """
    if not req.resume.strip() or not req.job_description.strip():
        raise HTTPException(400, "Both resume and job_description are required")
    
    # Score original
    orig_scores, _, _ = compute_ats_score(req.resume, req.job_description)
    
    # Generate optimized
    optimized, gen_time = generate_optimized(req.resume, req.job_description, req.num_beams)
    
    # Score optimized
    opt_scores, _, _ = compute_ats_score(optimized, req.job_description)
    
    improvement = round(opt_scores["overall"] - orig_scores["overall"], 4)
    
    return CompareResponse(
        original_score=ATSScore(**orig_scores),
        optimized_resume=optimized,
        optimized_score=ATSScore(**opt_scores),
        score_improvement=improvement,
        generation_time_seconds=round(gen_time, 2),
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check for monitoring and n8n webhook validation."""
    return HealthResponse(
        status="healthy" if model is not None else "model_not_loaded",
        model_loaded=model is not None,
        device=device,
        uptime_seconds=round(time.time() - start_time, 1),
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Get information about the loaded model."""
    total_params = sum(p.numel() for p in model.parameters()) if model else 0
    return ModelInfoResponse(
        model_dir=MODEL_DIR,
        model_name=model_name,
        device=device,
        max_source_length=MAX_SOURCE_LEN,
        max_target_length=MAX_TARGET_LEN,
        default_beams=NUM_BEAMS,
        total_parameters=total_params,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STARTUP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    import uvicorn
    
    print("""
╔══════════════════════════════════════════════════════════════╗
║         AI RESUME OPTIMIZER — API SERVER                     ║
║         Powered by your fine-tuned FLAN-T5 model             ║
╠══════════════════════════════════════════════════════════════╣
║  Endpoints:                                                  ║
║    POST /optimize    — Rewrite resume for ATS                ║
║    POST /score       — Score resume vs JD                    ║
║    POST /analyze-jd  — Extract JD requirements               ║
║    POST /compare     — Before/after comparison               ║
║    GET  /health      — Health check                          ║
║    GET  /docs        — Interactive API docs (Swagger)         ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "api_server:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )
