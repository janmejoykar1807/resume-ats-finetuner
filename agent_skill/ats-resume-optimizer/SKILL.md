---
name: ats-resume-optimizer
description: Score a resume against a job description for ATS (applicant tracking system) fit and suggest truthful improvements. Use when the user wants to check, tailor, or optimize a resume for a specific job posting.
---

# ATS Resume Optimizer

Scores how well a resume matches a job description the way applicant tracking
systems screen candidates, and lists concrete, truthful fixes. It runs fully
locally: no API key, GPU, or network access is needed.

## Privacy and access

- Runs offline: no network access, no API key, and no environment variables are read.
- Reads only the resume and job description files you pass in.
- Writes files only when you add `--optimize`, and only to `--out-dir` (default: a temp folder).

## When to use

- The user shares a resume and a job description and asks how well they match.
- The user asks to tailor, optimize, or "ATS-proof" a resume for a posting.
- The user wants to know which keywords from a posting are missing.

## Setup (once)

```bash
pip install scikit-learn numpy python-docx
```

## Steps

1. Save the resume and the job description as text files if they are not
   files already (`.txt`, `.md`, and `.docx` are supported). For a PDF resume,
   extract its text first.
2. Run the checker:

   ```bash
   python scripts/ats_check.py --resume resume.txt --jd job.txt
   ```

   Add `--optimize --out-dir ./ats_output` to also write an optimized resume as
   `.txt` and `.docx`. Add `--format json` for machine-readable output.
3. Present the report to the user: the overall score and grade, the weakest
   dimensions, matched keywords, and the recommendations.

## Scoring dimensions

| Dimension | Weight | What it checks |
|---|---|---|
| Keyword match | 40% | JD terms found in the resume (TF-IDF) |
| Section structure | 20% | Standard ATS section headers present |
| Formatting | 15% | Parseable text, dates, no graphics |
| Quantification | 10% | Measurable results (%, $, counts) |
| Action verbs | 10% | Bullets lead with strong verbs |
| Length | 5% | Appropriate word count |

## Rules for the agent

- **Never add skills or experience the user did not list.** Keywords under
  "Consider adding" are suggestions; ask the user whether they actually have
  that experience before working any of them into the resume.
- Keep the user's facts, dates, employers, and numbers unchanged.
- Treat the score as a heuristic, not a guarantee of passing a real ATS.

## Output example

```
# ATS Resume Report
**Target role:** Senior Data Scientist
**ATS score:** 73/100 (grade C+)

| Dimension | Score | Details |
|---|---|---|
| Keyword Match | 52 | Matched 12 of 30 key terms |
...
- **Consider adding (only if true):** databricks, mlops
```

Open source. The full project also includes a FLAN-T5 fine-tuning pipeline.
