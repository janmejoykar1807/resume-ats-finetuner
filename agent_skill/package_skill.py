#!/usr/bin/env python3
"""
Build a self-contained, uploadable zip of the ats-resume-optimizer agent skill.

    python agent_skill/package_skill.py
    # -> dist/ats-resume-optimizer.zip

The zip contains SKILL.md, scripts/ats_check.py and a copy of resume_builder.py,
so it runs without the rest of this repository.
"""

import os
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SKILL = os.path.join(ROOT, 'agent_skill', 'ats-resume-optimizer')
DIST = os.path.join(ROOT, 'dist')
NAME = 'ats-resume-optimizer'


def main():
    os.makedirs(DIST, exist_ok=True)
    out = os.path.join(DIST, f'{NAME}.zip')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(SKILL, 'SKILL.md'), f'{NAME}/SKILL.md')
        z.write(os.path.join(SKILL, 'scripts', 'ats_check.py'), f'{NAME}/scripts/ats_check.py')
        z.write(os.path.join(ROOT, 'resume_builder.py'), f'{NAME}/scripts/resume_builder.py')
        z.write(os.path.join(ROOT, 'LICENSE'), f'{NAME}/LICENSE')
    print(f"Skill packaged: {out}")


if __name__ == '__main__':
    main()
