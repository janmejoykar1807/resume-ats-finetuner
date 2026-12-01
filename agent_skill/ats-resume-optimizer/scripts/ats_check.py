#!/usr/bin/env python3
"""
ATS Resume Optimizer: agent-skill CLI

Scores a resume against a job description and (optionally) writes an
ATS-optimized version, using the rule-based engine from resume_builder.py.
No model training, GPU, or API key is required.

Usage:
    python ats_check.py --resume resume.txt --jd job.txt
    python ats_check.py --resume resume.docx --jd job.txt --optimize --out-dir ./out
    python ats_check.py --resume resume.txt --jd job.txt --format json

Inputs may be .txt, .md, or .docx. Progress logs go to stderr; the report
goes to stdout, so agents can capture it cleanly.
"""

import argparse
import contextlib
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
# resume_builder.py ships next to this script in the packaged skill, and lives
# at the repository root during development.
for candidate in (HERE, os.path.abspath(os.path.join(HERE, '..', '..', '..'))):
    if os.path.exists(os.path.join(candidate, 'resume_builder.py')):
        sys.path.insert(0, candidate)
        break

with contextlib.redirect_stdout(sys.stderr):  # keep import warnings off stdout
    from resume_builder import ResumeOptimizationPipeline  # noqa: E402


def read_text(path: str) -> str:
    if not os.path.exists(path):
        sys.exit(f"File not found: {path}")
    if path.lower().endswith('.docx'):
        try:
            from docx import Document
        except ImportError:
            sys.exit("Reading .docx needs python-docx: pip install python-docx")
        return '\n'.join(p.text for p in Document(path).paragraphs)
    with open(path, encoding='utf-8', errors='replace') as f:
        return f.read()


def to_markdown(r: dict, optimized: bool) -> str:
    before, after = r['before_score'], r['after_score']
    match = r['original_match']
    lines = [
        "# ATS Resume Report",
        "",
        f"**Target role:** {r['jd_analysis'].get('title', 'Unknown')}",
        f"**ATS score:** {before['overall_score']}/100 (grade {before['grade']})",
        f"**Likelihood:** {before['pass_likelihood']}",
        "",
        "## Score breakdown",
        "",
        "| Dimension | Score | Details |",
        "|---|---|---|",
    ]
    for dim, sub in before['subscores'].items():
        details = str(sub['details']).replace('|', '/')  # a raw pipe would break the table
        lines.append(f"| {dim.replace('_', ' ').title()} | {sub['score']} | {details} |")
    lines += [
        "",
        "## Keywords",
        "",
        f"- **Matched:** {', '.join(match['matched_keywords']) or 'none'}",
        f"- **Consider adding (only if true):** {', '.join(r['suggested_keywords']) or 'none'}",
    ]
    if before['recommendations']:
        lines += ["", "## Recommendations", ""]
        lines += [f"{i}. {rec}" for i, rec in enumerate(before['recommendations'], 1)]
    if optimized:
        lines += [
            "",
            "## Optimized version",
            "",
            f"Score after rewrite: {after['overall_score']}/100 (grade {after['grade']}).",
            f"Files: `{r['txt_path']}`, `{r['docx_path']}`",
        ]
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description="Score a resume against a job description for ATS fit.")
    ap.add_argument('--resume', required=True, help='Resume file (.txt, .md, .docx)')
    ap.add_argument('--jd', required=True, help='Job description file (.txt, .md, .docx)')
    ap.add_argument('--optimize', action='store_true', help='Also write an optimized resume (.txt + .docx)')
    ap.add_argument('--out-dir', default=None, help='Where to write optimized files (default: temp dir)')
    ap.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    args = ap.parse_args()

    resume_text, jd_text = read_text(args.resume), read_text(args.jd)
    if not resume_text.strip() or not jd_text.strip():
        sys.exit("Resume and job description must both contain text.")

    out_dir = args.out_dir or tempfile.mkdtemp(prefix='ats_')
    os.makedirs(out_dir, exist_ok=True)

    # api_key='' keeps the skill fully local and deterministic (rule-based mode),
    # even if ANTHROPIC_API_KEY happens to be set in the environment.
    pipeline = ResumeOptimizationPipeline(api_key=None)
    pipeline.generator.api_key = ''
    with contextlib.redirect_stdout(sys.stderr):
        results = pipeline.run(resume_text, jd_text, output_dir=out_dir)

    if not args.optimize:
        for key in ('txt_path', 'docx_path'):
            try:
                os.remove(results[key])
            except OSError:
                pass

    if args.format == 'json':
        payload = {
            'target_role': results['jd_analysis'].get('title'),
            'score': results['before_score']['overall_score'],
            'grade': results['before_score']['grade'],
            'pass_likelihood': results['before_score']['pass_likelihood'],
            'subscores': {k: v['score'] for k, v in results['before_score']['subscores'].items()},
            'matched_keywords': results['original_match']['matched_keywords'],
            'suggested_keywords': results['suggested_keywords'],
            'recommendations': results['before_score']['recommendations'],
        }
        if args.optimize:
            payload['optimized'] = {
                'score': results['after_score']['overall_score'],
                'grade': results['after_score']['grade'],
                'txt_path': results['txt_path'],
                'docx_path': results['docx_path'],
            }
        print(json.dumps(payload, indent=2))
    else:
        print(to_markdown(results, args.optimize))


if __name__ == '__main__':
    main()
