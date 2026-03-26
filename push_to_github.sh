#!/bin/bash
# ═══════════════════════════════════════════════════════════
# Push resume-ats-finetuner to GitHub
# Run this script from inside the resume-ats-finetuner folder
# ═══════════════════════════════════════════════════════════

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  Pushing resume-ats-finetuner to GitHub"
echo "═══════════════════════════════════════════════════════"
echo ""

# Step 1: Initialize git repo
echo "▸ Step 1: Initializing git repo..."
git init
git branch -M main

# Step 2: Add all files
echo "▸ Step 2: Adding files..."
git add .

# Step 3: Initial commit
echo "▸ Step 3: Creating initial commit..."
git commit -m "Initial commit: AI Resume ATS Fine-Tuner

- FLAN-T5 fine-tuning pipeline with synthetic data generation
- 3-strategy data gen (template, LLM-augmented, perturbation)
- HuggingFace Seq2SeqTrainer with bf16, gradient checkpointing
- Custom ROUGE + ATS evaluation metrics
- FastAPI REST server (6 endpoints) + n8n workflow template
- Interactive Jupyter tutorial (34 cells, 7 parts)
- Hardware auto-detection config guide
- Standalone resume optimizer (no training needed)
- React web UI with Claude API integration
- 13-page PDF documentation"

# Step 4: Add remote
echo "▸ Step 4: Adding GitHub remote..."
git remote add origin https://github.com/janmejoykar1807/resume-ats-finetuner.git

# Step 5: Push
echo "▸ Step 5: Pushing to GitHub..."
git push -u origin main

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  ✓ Done! Your repo is live at:"
echo "  https://github.com/janmejoykar1807/resume-ats-finetuner"
echo "═══════════════════════════════════════════════════════"
echo ""
