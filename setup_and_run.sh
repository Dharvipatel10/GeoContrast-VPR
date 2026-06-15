#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════════
# GeoContrast-VPR — One-shot setup & run script
# ══════════════════════════════════════════════════════════════════════════════
# Usage:  bash setup_and_run.sh [--fast] [--skip-install]
#
#   --fast          Run a 2-epoch smoke test instead of full training
#   --skip-install  Skip pip install (if already done)
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

FAST=false
SKIP_INSTALL=false
for arg in "$@"; do
  case $arg in
    --fast)         FAST=true ;;
    --skip-install) SKIP_INSTALL=true ;;
  esac
done

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║  GeoContrast-VPR Setup & Run                 ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# ── 1. Python environment ──────────────────────────────────────────────────
if [ "$SKIP_INSTALL" = false ]; then
  echo "▶ [1/6] Creating virtual environment …"
  python3 -m venv venv
  source venv/bin/activate
  pip install --upgrade pip --quiet
  echo "▶ [2/6] Installing dependencies …"
  pip install -r requirements.txt --quiet
  echo "      ✓ Dependencies installed"
else
  source venv/bin/activate 2>/dev/null || true
  echo "▶ [1-2/6] Skipping install (--skip-install)"
fi

# ── 2. Data ────────────────────────────────────────────────────────────────
echo "▶ [3/6] Generating synthetic dataset …"
python scripts/download_data.py --dataset synthetic --n_samples 2000
echo "      ✓ Data ready in data/processed/"

# ── 3. Spatial Benchmark ───────────────────────────────────────────────────
echo "▶ [4/6] Running spatial query benchmark …"
python scripts/benchmark_spatial.py --sizes 500 1000 2000 5000 --queries 20
echo "      ✓ Benchmark plots saved to outputs/benchmark/"

# ── 4. Training ────────────────────────────────────────────────────────────
echo "▶ [5/6] Training GeoContrast-VPR …"
if [ "$FAST" = true ]; then
  python scripts/train.py --config config/default.yaml --fast
else
  python scripts/train.py --config config/default.yaml
fi
echo "      ✓ Training complete. Checkpoints in outputs/checkpoints/"

# ── 5. Coreset ─────────────────────────────────────────────────────────────
echo "▶ [6/6] Building 10% coreset …"
python scripts/build_coreset.py \
  --checkpoint outputs/checkpoints/best_model.pth \
  --method facility_location \
  --ratio 0.1
echo "      ✓ Coreset indices saved to outputs/coreset/"

# ── Done ───────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║  ✓ All steps complete!                       ║"
echo "╠══════════════════════════════════════════════╣"
echo "║  Outputs:                                    ║"
echo "║    Training plots : outputs/plots/           ║"
echo "║    Checkpoints    : outputs/checkpoints/     ║"
echo "║    Benchmark      : outputs/benchmark/       ║"
echo "║    Coreset        : outputs/coreset/         ║"
echo "╠══════════════════════════════════════════════╣"
echo "║  Next steps:                                 ║"
echo "║  1. Evaluate:                                ║"
echo "║     python scripts/evaluate.py \\             ║"
echo "║       --checkpoint outputs/checkpoints/best_model.pth"
echo "║  2. Retrain on coreset:                      ║"
echo "║     python scripts/train.py \\                ║"
echo "║       --coreset outputs/coreset/coreset_indices.npy"
echo "║  3. Push to GitHub:                          ║"
echo "║     bash push_to_github.sh YOUR_USERNAME     ║"
echo "╚══════════════════════════════════════════════╝"
echo ""
