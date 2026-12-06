#!/bin/bash
#SBATCH --job-name=rt_geo_v6
#SBATCH --account=ai4wy-eap
#SBATCH --partition=gp-1
#SBATCH --gres=gpu:1
#SBATCH --time=20:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --output=/gscratch/mlatrach/RT_surrogate_model/logs/rt_geo_v6_%j.out
#SBATCH --error=/gscratch/mlatrach/RT_surrogate_model/logs/rt_geo_v6_%j.err

set -euo pipefail

# Usage:
#   sbatch train_geometry_holdout_v6.sbatch triangle
#   sbatch train_geometry_holdout_v6.sbatch affine
#   sbatch train_geometry_holdout_v6.sbatch similar
#   sbatch train_geometry_holdout_v6.sbatch sinusoidal
#   sbatch train_geometry_holdout_v6.sbatch sphere
#
# V6 intentionally reuses the already-built V5.2 shared physical-field cache.
# Do NOT rebuild the cache. V6 does not use reactive_surface.vtp C.

HOLDOUT="${1:-triangle}"

case "$HOLDOUT" in
    affine|similar|sinusoidal|sphere|triangle) ;;
    *)
        echo "ERROR: holdout geometry must be one of: affine similar sinusoidal sphere triangle"
        exit 2
        ;;
esac

PROJECT=/gscratch/mlatrach/RT_surrogate_model
CODE_DIR=$PROJECT/code
DATA_DIR=$PROJECT/data
CACHE_DIR=$PROJECT/outputs/geometry_holdout_v52/shared_cache
BASE_OUT=$PROJECT/outputs/geometry_holdout_v6
OUT_DIR=$BASE_OUT/$HOLDOUT

mkdir -p "$OUT_DIR" "$PROJECT/logs"
cd "$CODE_DIR"

if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON="${CONDA_PREFIX}/bin/python"
else
    source /apps/u/opt/linux/miniconda3/25.11.1/etc/profile.d/conda.sh
    conda activate rt_surrogate
    PYTHON="${CONDA_PREFIX}/bin/python"
fi

if [[ ! -f "$CACHE_DIR/cache_meta.json" ]]; then
    echo "ERROR: existing V5.2 shared cache not found:"
    echo "  $CACHE_DIR"
    exit 3
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "============================================================"
echo "V6 NONLOCAL BOUNDARY-COMPETITION GEOMETRY HOLDOUT"
echo "Job ID:              ${SLURM_JOB_ID:-unknown}"
echo "Node:                $(hostname)"
echo "Python:              $PYTHON"
echo "Holdout geometry:    $HOLDOUT"
echo "Shared cache:        $CACHE_DIR"
echo "Output:              $OUT_DIR"
echo "Physical C source:   internal.vtu only"
echo "surface.vtp C:       EXCLUDED"
echo "Boundary offsets:    0.01 0.02 0.04 r0"
echo "Growth operator:     periodic local blocks + global boundary attention"
echo "Attention:           width 96, 3 layers, 8 heads"
echo "Coupled step:        20 td"
echo "Rollout train:       16 steps = 320 td"
echo "Batch size:          8"
echo "Workers:             8"
echo "Prefetch factor:     4"
echo "Train starts/epoch:  55% random resample"
echo "Full validation:     every 10 epochs"
echo "Long drift monitor:  50/100/200 steps = 1000/2000/4000 td"
echo "Start:               $(date)"
echo "============================================================"

nvidia-smi || true

"$PYTHON" -u coupled_cfield_rollout_v6_geometry_holdout.py \
    --data-root "$DATA_DIR" \
    --out-dir "$OUT_DIR" \
    --cache-dir "$CACHE_DIR" \
    --holdout-geometry "$HOLDOUT" \
    --td-train-max 4000 \
    --eval-max-td 4000 \
    --pair-gap-td 20 \
    --state-stride-td 100 \
    --rollout-steps 16 \
    --n-theta 256 \
    --grid-size 200 \
    --grid-extent 3.75 \
    --c-offsets 0.01 0.02 0.04 \
    --flow-width 24 \
    --flow-modes 10 \
    --flow-blocks 3 \
    --flow-output-max 2.0 \
    --growth-width 96 \
    --growth-blocks 2 \
    --growth-kernel 5 \
    --growth-attention-layers 3 \
    --growth-attention-heads 8 \
    --growth-attention-dropout 0.0 \
    --growth-global-scale 0.50 \
    --vn-rate-scale 0.001 \
    --coverage-rate-scale 0.01 \
    --max-normal-step 0.15 \
    --min-normal-step -0.08 \
    --c-width 32 \
    --c-modes 12 \
    --c-blocks 4 \
    --c-output-max 1.60 \
    --c-delta-scale 0.25 \
    --step-loss-weights \
      1.00 1.03 1.06 1.10 \
      1.15 1.20 1.27 1.35 \
      1.45 1.55 1.67 1.80 \
      1.95 2.10 2.30 2.50 \
    --w-shape 1.00 \
    --w-shape-corr 0.10 \
    --w-solver-vn 1.50 \
    --w-solver-vn-corr 0.10 \
    --w-vn-winner 0.30 \
    --w-vn-contrast 0.15 \
    --w-disp 0.15 \
    --w-curvature 0.05 \
    --w-area 0.05 \
    --w-perimeter 0.03 \
    --w-coverage 0.25 \
    --w-coverage-rate 0.25 \
    --w-flow 0.75 \
    --w-flow-boundary 0.60 \
    --flow-supervision-every 1 \
    --w-c-all 0.35 \
    --w-c-near 0.90 \
    --w-c-boundary 0.90 \
    --w-c-grad 0.15 \
    --w-c-lap 0.03 \
    --near-band 0.15 \
    --state-noise-prob 0.35 \
    --shape-noise-std 0.002 \
    --c-noise-std 0.002 \
    --coverage-noise-std 0.01 \
    --val-fraction 0.15 \
    --train-sample-fraction 0.55 \
    --val-every 10 \
    --long-val-every 20 \
    --long-val-steps 50 100 200 \
    --long-val-max-cases 4 \
    --epochs 100 \
    --batch-size 8 \
    --num-workers 8 \
    --prefetch-factor 4 \
    --lr 8e-4 \
    --lr-patience 2 \
    --patience 5 \
    --teacher-start 0.90 \
    --teacher-end 0.05 \
    --teacher-decay-fraction 0.75 \
    --device cuda

echo "============================================================"
echo "Finished:            $(date)"
echo "Holdout geometry:    $HOLDOUT"
echo "Output:              $OUT_DIR"
echo "Checkpoint:          $OUT_DIR/best_coupled_rollout_v6_holdout_${HOLDOUT}.pt"
echo "============================================================"
