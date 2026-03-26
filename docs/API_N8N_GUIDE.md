# API Server + n8n Integration Guide

## Connect your fine-tuned model to n8n (or any workflow tool)

This turns your local AI model into a REST API that n8n, Zapier, Make, or any HTTP client can call.

---

## Quick Start (3 steps)

```bash
# 1. Make sure your model is trained
python run_pipeline.py  # Skip if already done

# 2. Start the API server
python api_server.py

# 3. Test it
curl -X POST http://localhost:8000/optimize \
  -H "Content-Type: application/json" \
  -d '{"resume": "John Smith\nDeveloper at TechCo\n- Worked on APIs", "job_description": "Senior Engineer\nRequirements: Python, AWS, Docker"}'
```

Server starts at `http://localhost:8000` with interactive docs at `http://localhost:8000/docs`.

---

## API Endpoints

| Endpoint | Method | What It Does | Best For |
|----------|--------|-------------|----------|
| `/optimize` | POST | Rewrites resume for ATS | Main n8n workflow |
| `/score` | POST | Scores resume vs JD (no rewrite) | Quick screening |
| `/analyze-jd` | POST | Extracts keywords from JD | Pre-analysis step |
| `/compare` | POST | Full before/after with scores | Dashboards, reports |
| `/health` | GET | Health check | n8n monitoring |
| `/docs` | GET | Swagger UI | Testing & exploration |

### Example: /optimize

```json
// POST http://localhost:8000/optimize
{
  "resume": "Your resume text here...",
  "job_description": "The job description here...",
  "num_beams": 4
}

// Response:
{
  "optimized_resume": "PROFESSIONAL SUMMARY\nResults-driven...",
  "ats_score": {
    "overall": 0.82,
    "keyword_coverage": 0.76,
    "section_structure": 1.0,
    "action_verbs": 0.85,
    "quantification": 0.67,
    "format_quality": 0.8
  },
  "generation_time_seconds": 3.2,
  "word_count": 342,
  "model_used": "finetuned_resume_model"
}
```

### Example: /compare (best for n8n)

```json
// POST http://localhost:8000/compare
{
  "resume": "Your resume...",
  "job_description": "The JD..."
}

// Response includes: original_score, optimized_resume, optimized_score, score_improvement
```

---

## n8n Setup

### Step 1: Import the workflow

1. Open n8n (self-hosted or cloud)
2. Go to **Workflows → Import from File**
3. Upload `n8n_workflow_template.json`

### Step 2: What the workflow does

```
Form (resume + JD)  →  HTTP Request to localhost:8000  →  Format  →  Google Sheets + Response
```

- **Resume Input Form**: Web form where you paste resume + JD
- **Call Local AI Model**: POST to your FastAPI server's `/compare` endpoint
- **Format Results**: Extracts scores and optimized resume into clean fields
- **Save to Google Sheets**: (optional, disabled by default) Logs results
- **Return Optimized Resume**: Shows the result back in the form

### Step 3: Connect Google Sheets (optional)

1. Enable the "Save to Google Sheets" node
2. Add your Google credentials
3. Create a sheet with columns: `optimized_resume`, `original_score`, `optimized_score`, `improvement`, `keyword_coverage`, `sections_score`, `action_verbs`, `quantification`, `generation_time`

### Step 4: Test

1. Start your API: `python api_server.py`
2. Activate the n8n workflow
3. Open the form URL n8n gives you
4. Paste a resume + JD and submit

---

## Extend the n8n Workflow

Here are nodes you can add to build a full job search automation:

```
LinkedIn Scraper  →  For Each Job  →  /compare endpoint  →  Filter (score > 70)  →  Google Sheets  →  Email top matches
```

### Add LinkedIn scraping
Use an **HTTP Request** node with Apify or BrightData to scrape LinkedIn jobs.

### Add email notifications
Add a **Gmail** node after the Format step to email yourself the top-scoring matches.

### Add PDF export
Add an **HTTP Request** node calling a HTML-to-PDF service to convert the optimized resume.

### Batch processing
Use a **Loop Over Items** node to process multiple JDs against your resume in one run.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_DIR` | `./finetuned_resume_model` | Path to your trained model |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8000` | Port number |
| `MAX_SOURCE_LEN` | `1024` | Max input tokens |
| `MAX_TARGET_LEN` | `768` | Max output tokens |
| `NUM_BEAMS` | `4` | Default beam search width |

```bash
# Example: custom port and model path
MODEL_DIR=./my_model PORT=9000 python api_server.py
```

---

## Run as a Background Service

### Linux/Mac (systemd or nohup)

```bash
# Quick background run
nohup python api_server.py > api.log 2>&1 &

# Or with systemd (create /etc/systemd/system/resume-api.service)
# [Unit]
# Description=AI Resume Optimizer API
# After=network.target
#
# [Service]
# User=your_username
# WorkingDirectory=/path/to/finetune_project
# ExecStart=/usr/bin/python api_server.py
# Restart=always
#
# [Install]
# WantedBy=multi-user.target
```

### Docker (optional)

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt fastapi uvicorn
COPY . .
CMD ["python", "api_server.py"]
```

```bash
docker build -t resume-api .
docker run -p 8000:8000 -v ./finetuned_resume_model:/app/finetuned_resume_model resume-api
```

---

## Architecture: How It All Fits Together

```
┌─────────────────────────────────────────────────────────────┐
│                     YOUR SYSTEM                              │
│                                                              │
│  ┌────────────┐     ┌──────────────────┐     ┌──────────┐  │
│  │ n8n        │     │ FastAPI Server   │     │ FLAN-T5  │  │
│  │ Workflow   │────▶│ (api_server.py)  │────▶│ Model    │  │
│  │            │◀────│ localhost:8000   │◀────│ (GPU)    │  │
│  └────────────┘     └──────────────────┘     └──────────┘  │
│       │                                                      │
│       ▼                                                      │
│  ┌────────────┐     ┌──────────────────┐                    │
│  │ Google     │     │ Gmail            │                    │
│  │ Sheets     │     │ Notifications    │                    │
│  └────────────┘     └──────────────────┘                    │
│                                                              │
│  Everything runs locally — no data leaves your machine       │
│  (except Google Sheets/Gmail if you enable those nodes)      │
└─────────────────────────────────────────────────────────────┘
```
