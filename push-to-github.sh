#!/usr/bin/env bash
# Create GitHub repo and push (no need to open github.com).
# One-time: install gh and log in:
#   brew install gh
#   gh auth login
set -e
cd "$(dirname "$0")"
REPO_NAME="${1:-LOCAL-AI-AGENT}"
gh repo create "$REPO_NAME" --public --source=. --remote=origin --push
echo "Done. Repo: https://github.com/$(gh api user -q .login)/$REPO_NAME"
