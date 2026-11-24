#!/bin/bash
set -euo pipefail
cd /workspace/higen-sbm-repro-next
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
.venv/bin/python -u investigate_sbm_plateau.py --task objective --output exp/plateau-objective-fixed
.venv/bin/python -u investigate_sbm_plateau.py --task sampling --policy released --epochs 1000 --output exp/plateau-sampling-released
.venv/bin/python -u investigate_sbm_plateau.py --task sampling --policy ancestral --epochs 1000 --output exp/plateau-sampling-ancestral

