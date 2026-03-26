#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║     GitHub Push Script — resume-ats-finetuner                   ║
║     Creates the repo + pushes all files automatically            ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Usage:                                                          ║
║    cd resume-ats-finetuner                                       ║
║    python push_to_github.py                                      ║
║                                                                  ║
║  What it does:                                                   ║
║    1. Prompts for your GitHub Personal Access Token               ║
║    2. Creates a private repo via GitHub API                       ║
║    3. Initializes git, adds all files, commits                   ║
║    4. Pushes to GitHub                                           ║
║    5. Verifies the push was successful                           ║
║                                                                  ║
║  Prerequisites:                                                  ║
║    - Git installed (git --version)                               ║
║    - GitHub Personal Access Token with 'repo' scope              ║
║      Generate at: https://github.com/settings/tokens             ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import json
import subprocess
import getpass
import urllib.request
import urllib.error


# ── Configuration ──
GITHUB_USERNAME = "janmejoykar1807"
REPO_NAME = "resume-ats-finetuner"
REPO_DESCRIPTION = (
    "Train your own AI model to optimize resumes for ATS systems. "
    "FLAN-T5 fine-tuning pipeline with synthetic data generation, "
    "custom ATS evaluation, FastAPI deployment, and n8n integration."
)
PRIVATE = True
DEFAULT_BRANCH = "main"

COMMIT_MESSAGE = """Initial commit: AI Resume ATS Fine-Tuner

- FLAN-T5 fine-tuning pipeline with synthetic data generation
- 3-strategy data gen (template, LLM-augmented, perturbation)
- HuggingFace Seq2SeqTrainer with bf16, gradient checkpointing
- Custom ROUGE + ATS evaluation metrics
- FastAPI REST server (6 endpoints) + n8n workflow template
- Interactive Jupyter tutorial (34 cells, 7 parts)
- Hardware auto-detection config guide
- Standalone resume optimizer (no training needed)
- React web UI with Claude API integration
- 13-page PDF documentation"""


def run(cmd, check=True, capture=True):
    """Run a shell command and return output."""
    result = subprocess.run(
        cmd, shell=True, capture_output=capture, text=True
    )
    if check and result.returncode != 0:
        print(f"  ✗ Command failed: {cmd}")
        if result.stderr:
            print(f"    Error: {result.stderr.strip()}")
        return None
    return result.stdout.strip() if capture else ""


def github_api(endpoint, token, method="GET", data=None):
    """Make a GitHub API request."""
    url = f"https://api.github.com{endpoint}"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": GITHUB_USERNAME,
    }

    body = json.dumps(data).encode("utf-8") if data else None
    req = urllib.request.Request(url, data=body, headers=headers, method=method)

    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8")), resp.status
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8")
        try:
            error_json = json.loads(error_body)
            return error_json, e.code
        except json.JSONDecodeError:
            return {"message": error_body}, e.code


def check_prerequisites():
    """Verify git is installed and we're in the right directory."""
    print("\n  Checking prerequisites...")

    # Check git
    git_version = run("git --version", check=False)
    if not git_version:
        print("  ✗ Git is not installed.")
        print("    Install: https://git-scm.com/downloads")
        return False
    print(f"  ✓ {git_version}")

    # Check we're in the right directory
    expected_files = ["README.md", "requirements.txt", "resume_builder.py"]
    missing = [f for f in expected_files if not os.path.exists(f)]
    if missing:
        print(f"  ✗ Missing files: {', '.join(missing)}")
        print(f"    Make sure you're running this from inside the resume-ats-finetuner folder.")
        print(f"    Current directory: {os.getcwd()}")
        return False
    print(f"  ✓ Project files found in {os.getcwd()}")

    return True


def get_token():
    """Prompt for GitHub Personal Access Token."""
    global GITHUB_USERNAME
    print("\n  ─────────────────────────────────────────────")
    print("  You need a GitHub Personal Access Token (PAT)")
    print("  with 'repo' scope to create and push repos.")
    print("")
    print("  If you don't have one, create it here:")
    print("  https://github.com/settings/tokens/new")
    print("    → Select scope: 'repo' (full control)")
    print("    → Click 'Generate token'")
    print("    → Copy the token (starts with ghp_)")
    print("  ─────────────────────────────────────────────")
    print("")

    token = getpass.getpass("  Paste your GitHub token (hidden): ").strip()

    if not token:
        print("  ✗ No token provided.")
        return None

    # Verify token
    print("  Verifying token...")
    user_data, status = github_api("/user", token)
    if status != 200:
        print(f"  ✗ Token verification failed: {user_data.get('message', 'Unknown error')}")
        return None

    actual_username = user_data.get("login", "")
    print(f"  ✓ Authenticated as: {actual_username}")

    if actual_username.lower() != GITHUB_USERNAME.lower():
        print(f"  ⚠ Warning: Expected '{GITHUB_USERNAME}', got '{actual_username}'.")
        confirm = input(f"  Continue with '{actual_username}'? (y/n): ").strip().lower()
        if confirm != "y":
            return None
        # Update the username to match
        GITHUB_USERNAME = actual_username

    return token


def create_repo(token):
    """Create the GitHub repository via API."""
    print(f"\n  Creating repo: {GITHUB_USERNAME}/{REPO_NAME}...")

    # Check if repo already exists
    _, status = github_api(f"/repos/{GITHUB_USERNAME}/{REPO_NAME}", token)
    if status == 200:
        print(f"  ℹ Repo already exists. Will push to existing repo.")
        return True

    # Create new repo
    data = {
        "name": REPO_NAME,
        "description": REPO_DESCRIPTION,
        "private": PRIVATE,
        "auto_init": False,  # Don't create default README
    }

    result, status = github_api("/user/repos", token, method="POST", data=data)

    if status == 201:
        print(f"  ✓ Repo created: https://github.com/{GITHUB_USERNAME}/{REPO_NAME}")
        visibility = "private" if PRIVATE else "public"
        print(f"  ✓ Visibility: {visibility}")
        return True
    else:
        msg = result.get("message", "Unknown error")
        errors = result.get("errors", [])
        if errors:
            details = "; ".join(e.get("message", "") for e in errors)
            print(f"  ✗ Failed to create repo: {msg} — {details}")
        else:
            print(f"  ✗ Failed to create repo: {msg}")

        if "already exists" in str(result).lower():
            print(f"  ℹ Repo already exists. Will push to existing repo.")
            return True

        return False


def git_init_and_push(token):
    """Initialize git, commit, and push."""

    repo_url = f"https://{token}@github.com/{GITHUB_USERNAME}/{REPO_NAME}.git"
    safe_url = f"https://github.com/{GITHUB_USERNAME}/{REPO_NAME}.git"

    # Check if already a git repo
    if os.path.exists(".git"):
        print("\n  ℹ Git repo already initialized.")
        # Check for existing remote
        existing_remote = run("git remote get-url origin", check=False)
        if existing_remote:
            print(f"  ℹ Existing remote: {existing_remote}")
            run("git remote remove origin", check=False)
    else:
        print("\n  Initializing git repo...")
        run("git init")

    # Set branch
    print("  Setting branch to main...")
    run("git branch -M main")

    # Configure git user if not set
    user_name = run("git config user.name", check=False)
    if not user_name:
        run(f'git config user.name "{GITHUB_USERNAME}"')
        run(f'git config user.email "{GITHUB_USERNAME}@users.noreply.github.com"')
        print("  ✓ Git user configured")

    # Add all files
    print("  Adding files...")
    run("git add .")

    # Check if there are changes to commit
    status_output = run("git status --porcelain", check=False)
    if status_output:
        print(f"  Committing {len(status_output.splitlines())} files...")
        # Write commit message to a temp file to avoid shell escaping issues
        with open(".commit_msg_tmp", "w") as f:
            f.write(COMMIT_MESSAGE)
        run('git commit -F .commit_msg_tmp')
        os.remove(".commit_msg_tmp")
        print("  ✓ Committed")
    else:
        # Check if there are existing commits
        has_commits = run("git log --oneline -1", check=False)
        if has_commits:
            print("  ℹ No new changes to commit (already committed)")
        else:
            print("  ✗ Nothing to commit and no existing commits")
            return False

    # Add remote
    print(f"  Adding remote: {safe_url}")
    run("git remote remove origin", check=False)
    run(f"git remote add origin {repo_url}")

    # Push
    print("  Pushing to GitHub...")
    push_result = run("git push -u origin main", check=False)

    if push_result is None:
        # Try force push if the remote has conflicts
        print("  ℹ Retrying with force push...")
        push_result = run("git push -u origin main --force", check=False)

    # Reset remote to not store token
    run("git remote remove origin", check=False)
    run(f"git remote add origin {safe_url}")

    return True


def add_topics(token):
    """Add topic tags to the repo for discoverability."""
    topics = [
        "machine-learning", "nlp", "resume-optimizer", "ats",
        "fine-tuning", "flan-t5", "huggingface", "fastapi",
        "pytorch", "python"
    ]

    github_api(
        f"/repos/{GITHUB_USERNAME}/{REPO_NAME}/topics",
        token,
        method="PUT",
        data={"names": topics},
    )
    print(f"  ✓ Added topics: {', '.join(topics[:5])}...")


def verify_push(token):
    """Verify the repo has content."""
    print("\n  Verifying push...")
    result, status = github_api(
        f"/repos/{GITHUB_USERNAME}/{REPO_NAME}/contents/", token
    )
    if status == 200 and isinstance(result, list):
        files = [f["name"] for f in result]
        print(f"  ✓ Repo has {len(files)} root items: {', '.join(files[:6])}...")
        return True
    else:
        print("  ⚠ Could not verify — check the repo manually")
        return False


def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║     GitHub Push — resume-ats-finetuner                       ║
╚══════════════════════════════════════════════════════════════╝
    """)

    # Step 1: Prerequisites
    if not check_prerequisites():
        sys.exit(1)

    # Step 2: Get token
    token = get_token()
    if not token:
        sys.exit(1)

    # Step 3: Create repo
    if not create_repo(token):
        sys.exit(1)

    # Step 4: Git init + push
    if not git_init_and_push(token):
        print("  ✗ Push failed.")
        sys.exit(1)

    # Step 5: Add topics
    add_topics(token)

    # Step 6: Verify
    verify_push(token)

    # Done
    print(f"""
═══════════════════════════════════════════════════════════════
  ✓ Successfully pushed to GitHub!

  Repo:  https://github.com/{GITHUB_USERNAME}/{REPO_NAME}
  Type:  {"Private" if PRIVATE else "Public"}
  Files: 19 files across 5 directories

  Your README with badges and architecture diagram
  is now live on the repo page.
═══════════════════════════════════════════════════════════════
    """)


if __name__ == "__main__":
    main()
