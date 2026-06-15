#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════════
# push_to_github.sh
# ══════════════════════════════════════════════════════════════════════════════
# Initialises the git repo and pushes to your GitHub account.
#
# Prerequisites:
#   1. Install GitHub CLI:  https://cli.github.com/
#      OR set GITHUB_TOKEN environment variable and use curl method below.
#   2. Be in the project root directory.
#
# Usage:
#   bash push_to_github.sh YOUR_GITHUB_USERNAME
#   bash push_to_github.sh YOUR_GITHUB_USERNAME --private
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

USERNAME="${1:-}"
VISIBILITY="public"
REPO_NAME="geocontrast-vpr"

if [ -z "$USERNAME" ]; then
  echo "Usage: bash push_to_github.sh YOUR_GITHUB_USERNAME [--private]"
  exit 1
fi

if [ "${2:-}" = "--private" ]; then
  VISIBILITY="private"
fi

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║  GeoContrast-VPR → GitHub                    ║"
echo "╚══════════════════════════════════════════════╝"
echo "  User      : $USERNAME"
echo "  Repo      : $REPO_NAME"
echo "  Visibility: $VISIBILITY"
echo ""

# ── 1. Initialise git ─────────────────────────────────────────────────────────
if [ ! -d ".git" ]; then
  echo "▶ Initialising git repository …"
  git init
  git branch -M main
fi

# ── 2. Configure git (if not set) ─────────────────────────────────────────────
if ! git config user.email &>/dev/null; then
  echo "▶ Configuring git identity …"
  read -p "  Your name  : " GIT_NAME
  read -p "  Your email : " GIT_EMAIL
  git config user.name  "$GIT_NAME"
  git config user.email "$GIT_EMAIL"
fi

# ── 3. Create .gitkeep files for required empty directories ───────────────────
for d in data/raw data/processed outputs/checkpoints outputs/plots outputs/benchmark outputs/coreset notebooks assets; do
  mkdir -p "$d"
  if [ -z "$(ls -A "$d" 2>/dev/null)" ]; then
    touch "$d/.gitkeep"
  fi
done

# ── 4. Stage all files ────────────────────────────────────────────────────────
echo "▶ Staging files …"
git add .
git status --short | head -30

# ── 5. Initial commit ─────────────────────────────────────────────────────────
echo "▶ Creating initial commit …"
git commit -m "feat: initial GeoContrast-VPR implementation

- Dual-stream ViT network for cross-view geo-localization
- Geo-aware hard negative sampling with R-tree spatial index
- GeoNCE + Triplet loss functions
- Facility location coreset compression (10% data retention)
- Spatial query benchmark (R-tree vs brute-force)
- Full training / evaluation / coreset pipeline
- Unit tests for spatial index, losses, and coreset selection
" 2>/dev/null || echo "  (nothing new to commit)"

# ── 6. Create GitHub repo ─────────────────────────────────────────────────────
REMOTE_URL="https://github.com/$USERNAME/$REPO_NAME.git"

if command -v gh &>/dev/null; then
  echo "▶ Creating GitHub repository via gh CLI …"
  gh repo create "$REPO_NAME" --$VISIBILITY --source=. --remote=origin --push \
    --description "Cross-View Visual Place Recognition with Geo-Aware Hard Negative Sampling" \
    || echo "  Repo may already exist — pushing to existing remote."
  echo "✓ Repository created and pushed!"
else
  echo ""
  echo "  gh CLI not found. Manual steps to create the repo:"
  echo ""
  echo "  Option A — GitHub CLI (recommended):"
  echo "    brew install gh   # macOS"
  echo "    sudo apt install gh  # Ubuntu"
  echo "    gh auth login"
  echo "    bash push_to_github.sh $USERNAME"
  echo ""
  echo "  Option B — Web + git push:"
  echo "    1. Go to https://github.com/new"
  echo "    2. Create repo named: $REPO_NAME"
  echo "    3. Run these commands:"
  echo ""
  echo "       git remote add origin $REMOTE_URL"
  echo "       git push -u origin main"
  echo ""
  echo "  Option C — GitHub token (CI/CD):"
  echo "    export GITHUB_TOKEN=ghp_your_token_here"
  echo "    curl -s -X POST https://api.github.com/user/repos \\"
  echo "      -H \"Authorization: token \$GITHUB_TOKEN\" \\"
  echo "      -d '{\"name\":\"$REPO_NAME\",\"description\":\"GeoContrast-VPR\",\"private\":false}'"
  echo "    git remote add origin $REMOTE_URL"
  echo "    git push -u origin main"
fi

echo ""
echo "  Repository URL: https://github.com/$USERNAME/$REPO_NAME"
echo ""
