<p align="center">
  <h1 align="center">Resume ATS Fine-Tuner</h1>
  <p align="center">
    <strong>Train your own AI model to optimize resumes for ATS systems</strong>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/python-3.9+-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface&logoColor=white" alt="HuggingFace">
    <img src="https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white" alt="FastAPI">
    <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
  </p>
</p>

---

An end-to-end ML pipeline that generates synthetic training data, fine-tunes a FLAN-T5 model on resume optimization, evaluates with ROUGE + ATS-specific metrics, and deploys as a REST API compatible with n8n workflow automation.

## Highlights

- **Fine-tune FLAN-T5** (small → xl) on synthetic resume/JD pairs using HuggingFace Trainer
- **3-strategy data generation**: template-based, LLM-augmented (Claude), and perturbation
- **Custom ATS scoring engine** with keyword coverage, section detection, action verbs, and quantification metrics
- **FastAPI deployment** with 6 endpoints + Swagger docs — plug into n8n, Zapier, or any HTTP client
- **Interactive Jupyter tutorial** — 34 cells walking through every ML concept step by step
- **$0 per inference** after training — runs 100% locally on your GPU
- **Agent skill included** — use the ATS checker straight from Claude Code, Codex, or Cursor

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     RESUME ATS FINE-TUNER                            │
│                                                                      │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────────┐     │
│  │  Synthetic    │     │  Fine-Tune   │     │  Evaluate        │     │
│  │  Data Gen     │────▶│  FLAN-T5     │────▶│  ROUGE + ATS     │     │
│  │  (3 strategies)│    │  (HuggingFace)│    │  Metrics         │     │
│  └──────────────┘     └──────────────┘     └────────┬─────────┘     │
│        │                     │                       │               │
│  Templates +           bf16, gradient          ┌─────┴──────┐       │
│  LLM distillation +   checkpointing,          │  Deploy     │       │
│  Perturbation          early stopping          │  FastAPI +  │       │
│                                                │  n8n        │       │
│                                                └────────────┘       │
└─────────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Option A: Jupyter Notebook (recommended for learning)

```bash
git clone https://github.com/janmejoykar1807/resume-ats-finetuner.git
cd resume-ats-finetuner
pip install -r requirements.txt

# Step 1: Detect GPU + get optimal config
jupyter notebook notebooks/Optimal_Config_Guide.ipynb

# Step 2: Run the full tutorial
jupyter notebook notebooks/Resume_AI_FineTuning_Tutorial.ipynb
```

### Option B: CLI Pipeline (one command)

```bash
cd finetune_pipeline
python run_pipeline.py --num-samples 1000 --model google/flan-t5-large --epochs 4
```

### Option C: Instant Use (no training needed)

```bash
python resume_builder.py
# Paste resume → paste JD → get optimized resume + DOCX
```

### Option D: Agent Skill (Claude Code, Codex, Cursor)

```bash
pip install scikit-learn numpy python-docx
python agent_skill/ats-resume-optimizer/scripts/ats_check.py --resume resume.txt --jd job.txt
# Add --optimize --out-dir ./out for a rewritten .txt + .docx, or --format json
```

Build a self-contained zip for upload to a skills marketplace:

```bash
python agent_skill/package_skill.py   # → dist/ats-resume-optimizer.zip
```

The optimizer never adds skills you didn't list. Missing job-description keywords
are shown as suggestions to add only if they're true.

## Project Structure

```
resume-ats-finetuner/
│
├── notebooks/                              # ★ START HERE
│   ├── Optimal_Config_Guide.ipynb          # Auto-detect GPU, generate config
│   └── Resume_AI_FineTuning_Tutorial.ipynb # Full tutorial (34 cells, 7 parts)
│
├── finetune_pipeline/                      # Core ML pipeline
│   ├── run_pipeline.py                     # Master orchestrator
│   ├── config.py                           # Hyperparameters & settings
│   ├── data_generator.py                   # Synthetic data (3 strategies)
│   ├── trainer.py                          # HuggingFace Seq2SeqTrainer
│   ├── evaluator.py                        # ROUGE + ATS evaluation
│   ├── inference.py                        # Local model inference
│   ├── api_server.py                       # FastAPI REST server
│   └── n8n_workflow_template.json          # n8n importable workflow
│
├── web_app/
│   └── ats-resume-optimizer.jsx            # React UI with Claude API
│
├── agent_skill/
│   ├── ats-resume-optimizer/               # Agent skill (SKILL.md + CLI)
│   └── package_skill.py                    # Builds dist/ats-resume-optimizer.zip
│
├── docs/
│   ├── AI_Resume_Builder_Complete_Guide.pdf # 13-page printable guide
│   └── API_N8N_GUIDE.md                    # API + n8n deployment
│
├── resume_builder.py                       # Standalone optimizer (no training)
├── demo_run.py                             # Quick demo with sample data
├── requirements.txt                        # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

## Hardware Requirements

| GPU | Best Model | Precision | Training Time (1000 samples) |
|-----|-----------|-----------|------------------------------|
| RTX 4070 Ti Super (16GB) | `flan-t5-large` | bf16 | ~40 min |
| RTX 3080/3090 (10-24GB) | `flan-t5-large` | bf16 | ~50 min |
| Apple M2/M3 | `flan-t5-base` | fp32 | ~90 min |
| CPU only | `flan-t5-small` | fp32 | ~3 hrs |

Run the [Config Guide notebook](notebooks/Optimal_Config_Guide.ipynb) for auto-detection.

## Pipeline Modules

| Module | Purpose | Key ML Concept |
|--------|---------|----------------|
| `data_generator.py` | Generate (resume, JD, optimized) triples | Synthetic data, model distillation |
| `trainer.py` | Fine-tune FLAN-T5 with HuggingFace | Transfer learning, seq2seq |
| `evaluator.py` | ROUGE-1/2/L + ATS-specific metrics | Domain-specific evaluation |
| `config.py` | Centralized hyperparameters | Experiment management |
| `api_server.py` | REST API with 6 endpoints | Model deployment |
| `resume_builder.py` | Rule-based optimizer (no training) | NLP, TF-IDF matching |

## API Endpoints

After training, deploy your model as a REST API:

```bash
cd finetune_pipeline
python api_server.py
# → http://localhost:8000/docs
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/optimize` | POST | Rewrite resume for ATS |
| `/score` | POST | Score resume vs JD |
| `/compare` | POST | Before/after with score delta |
| `/analyze-jd` | POST | Extract JD keywords |
| `/health` | GET | Health check |
| `/model-info` | GET | Loaded model details |

Interactive Swagger docs are served at `/docs`.

## n8n Integration

Import `finetune_pipeline/n8n_workflow_template.json` into n8n for automated resume optimization with web forms, Google Sheets logging, and email alerts. See [API_N8N_GUIDE.md](docs/API_N8N_GUIDE.md) for setup.

## Configuration

| Variable | Used by | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | `resume_builder.py`, `data_generator.py` | Optional: LLM rewriting and LLM-augmented training data |
| `ANTHROPIC_MODEL` | same | Optional: override the Claude model (default `claude-sonnet-5-5`) |
| `MODEL_DIR` | `api_server.py` | Path to your fine-tuned model (default `./finetuned_resume_model`) |

## Tech Stack

- **Model**: Google FLAN-T5 (small / base / large / xl)
- **Training**: PyTorch, HuggingFace Transformers, Accelerate
- **Evaluation**: Custom ROUGE scorer, ATS metrics engine
- **API**: FastAPI, Uvicorn, Pydantic
- **NLP**: scikit-learn (TF-IDF), NumPy
- **Export**: python-docx (Word documents)
- **Automation**: n8n workflow integration
- **Frontend**: React (optional web UI)

## License

MIT License — see [LICENSE](LICENSE) for details.
