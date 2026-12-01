#!/usr/bin/env python3
"""
Build a self-contained, uploadable zip of the ats-resume-optimizer agent skill.

    python agent_skill/package_skill.py
    # -> dist/ats-resume-optimizer.zip

The zip contains SKILL.md, scripts/ats_check.py and an OFFLINE copy of
resume_builder.py. The offline copy has the optional Claude API rewrite mode
and the interactive CLI removed, so the packaged skill reads no API key, no
environment variables and makes no network calls. The build fails if any
network or credential code is left in the package.
"""

import os
import re
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SKILL = os.path.join(ROOT, 'agent_skill', 'ats-resume-optimizer')
DIST = os.path.join(ROOT, 'dist')
NAME = 'ats-resume-optimizer'

# Offline replacement for the ResumeGenerator header, __init__, generate()
# and the Claude API method. The rule-based method that follows is kept as is.
OFFLINE_GENERATOR_HEAD = '''class ResumeGenerator:
    """
    Generates an optimized resume with a rule-based rewriter (offline build).

    - Restructures sections in ATS-preferred order
    - Lists missing JD keywords as suggestions (never adds unverified skills)
    - Enhances bullet points with action verbs
    """

    def __init__(self, offline: bool = True):
        self.suggested_keywords = []

    def generate(self, parsed_resume: dict, jd_analysis: dict, semantic_match: dict) -> str:
        """Generate an optimized resume locally."""
        self.suggested_keywords = []
        return self._rule_based_generate(parsed_resume, jd_analysis, semantic_match)

'''

# Anything matching these must not survive into the package.
FORBIDDEN = [r'anthropic', r'urllib', r'os\.environ', r'https?://', r'api_key', r'requests\.', r'socket']


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"Packaging failed: expected one match for {old[:60]!r}")
    return text.replace(old, new)


def build_offline_builder(src: str) -> str:
    # 1. Swap the LLM-capable generator head for the offline one.
    start = src.index('class ResumeGenerator:')
    end = src.index('    def _rule_based_generate(')
    src = src[:start] + OFFLINE_GENERATOR_HEAD + src[end:]

    # 2. The pipeline no longer takes an API key.
    src = replace_once(src, 'def __init__(self, api_key: str = None, offline: bool = False):',
                       'def __init__(self, offline: bool = True):')
    src = replace_once(src, 'ResumeGenerator(api_key=api_key, offline=offline)',
                       'ResumeGenerator(offline=offline)')

    # 3. Drop the interactive CLI (it reads the API key); ats_check.py is the entry point.
    cli = src.index('# INTERACTIVE CLI')
    cli = src.rindex('\n# ', 0, cli)  # start of the separator line above it
    src = src[:cli].rstrip() + '\n'

    # 4. Wording: no LLM mode exists in this build.
    src = src.replace('LLM-powered resume rewriter ', 'Rule-based resume rewriter  ')
    src = src.replace('(LLM-Powered)', '(Rule-Based, Offline)')
    src = src.replace('LLM or rule-based', 'rule-based')
    src = src.replace('and LLM generation.', 'and rule-based generation.')
    src = src.replace('Rule-based resume optimization (no LLM needed).', 'Rule-based resume optimization.')
    src = src.replace('   python resume_builder.py                                       ║\n'
                      '║   (Follow the interactive prompts)                               ║',
                      '   Imported by scripts/ats_check.py (offline build)               ║\n'
                      '║                                                                  ║')

    leftovers = [p for p in FORBIDDEN if re.search(p, src, re.IGNORECASE)]
    if leftovers:
        raise SystemExit(f"Packaging failed: offline build still matches {leftovers}")
    return src


def main():
    os.makedirs(DIST, exist_ok=True)
    with open(os.path.join(ROOT, 'resume_builder.py'), encoding='utf-8') as f:
        offline_builder = build_offline_builder(f.read())

    for path in (os.path.join(SKILL, 'SKILL.md'), os.path.join(SKILL, 'scripts', 'ats_check.py')):
        with open(path, encoding='utf-8') as f:
            leftovers = [p for p in FORBIDDEN if re.search(p, f.read(), re.IGNORECASE)]
        if leftovers:
            raise SystemExit(f"Packaging failed: {os.path.basename(path)} matches {leftovers}")

    out = os.path.join(DIST, f'{NAME}.zip')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(SKILL, 'SKILL.md'), f'{NAME}/SKILL.md')
        z.write(os.path.join(SKILL, 'scripts', 'ats_check.py'), f'{NAME}/scripts/ats_check.py')
        z.writestr(f'{NAME}/scripts/resume_builder.py', offline_builder)
        z.write(os.path.join(ROOT, 'LICENSE'), f'{NAME}/LICENSE')
    print(f"Skill packaged (offline build): {out}")


if __name__ == '__main__':
    main()
