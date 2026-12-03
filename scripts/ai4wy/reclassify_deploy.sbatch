#!/bin/bash
# Re-run classifiers on a deployment's existing MegaDetector boxes (no
# detection pass), every camera folder in turn, then score every model
# against the labels in one `wytrap eval`.
#
# Use after a classifier or vocabulary fix, e.g. the candidate-set fix that
# lets AddaxAI's genus-level classes (deer, fox) through:
#
#   DATA_DIR=/project/uwyo-0007/data/underpass_i80_ingested/December_2018 \
#       sbatch scripts/ai4wy/reclassify_deploy.sbatch
#
# Env-vars:
#   DATA_DIR    deploy data folder: output/<camera>/ from deploy_cameras.sh  [required]
#   MODELS      which classifiers to re-run: "addax", "speciesnet" or both
#               (default "addax"); "none" re-runs nothing and only evaluates
#   RUN_TAG     appended to every folder this job writes (default "maskfix"):
#               output/<camera>/addax-...-mdv1000-redwood-maskfix/. Earlier runs
#               are never overwritten, and the eval scores old and new side by
#               side. Empty RUN_TAG= writes over the original folders.
#   VOCAB       default taxonomy/wyoming_vocab.csv
#   DETECTOR    only used to find the folder names (default MDV1000-redwood)
#   ZOO         AddaxAI model(s), default Addax-Data-Science/WUSA-SDZWA-v1
#   ADMIN1      geofence state for SpeciesNet (default WY)
#   EVAL=0      skip the evaluation at the end (also skipped without labels.json)
#SBATCH --job-name=wytrap-reclassify
#SBATCH --account=uwyo-0007
#SBATCH --partition=gp-1,gp-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/wytrap-reclassify-%j.out
#SBATCH --error=logs/wytrap-reclassify-%j.err

set -euo pipefail
umask 002
mkdir -p logs

PROJECT_ROOT="${PROJECT_ROOT:-/project/uwyo-0007/software}"
VENV="${VENV:-$PROJECT_ROOT/.venv-wytrap}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/models}"
export TORCH_HOME="${TORCH_HOME:-$PROJECT_ROOT/models/torch}"

[[ -n "${DATA_DIR:-}" && -d "$DATA_DIR/output" ]] || { echo "DATA_DIR must hold output/<camera>/ (got '${DATA_DIR:-}')"; exit 2; }
MODELS="${MODELS:-addax}"
VOCAB="${VOCAB:-taxonomy/wyoming_vocab.csv}"
DETECTOR="${DETECTOR:-MDV1000-redwood}"
ZOO="${ZOO:-Addax-Data-Science/WUSA-SDZWA-v1}"
ADMIN1="${ADMIN1:-WY}"
RUN_TAG="${RUN_TAG-maskfix}"
SUFFIX="${RUN_TAG:+-$RUN_TAG}"
VTAG=$(basename "$VOCAB" .csv)
DTAG=$(echo "$DETECTOR" | tr '[:upper:]' '[:lower:]')

source "$VENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"
echo "node: $(hostname)  data: $DATA_DIR  models: $MODELS  vocab: $VOCAB  run tag: ${RUN_TAG:-<none: overwrite>}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

N=0
for CAM in "$DATA_DIR"/output/*/; do
    CAM="${CAM%/}"
    # the boxes: written by the one detection pass (the BioCLIP run folder)
    BOXES="$CAM/bioclip-$VTAG-$DTAG/all_records.jsonl"
    if [[ ! -f "$BOXES" ]]; then
        echo "skip $(basename "$CAM"): no $BOXES"
        continue
    fi
    N=$((N + 1))
    for MODEL in $MODELS; do
        case "$MODEL" in
          none) ;;
          addax)
            for M in $ZOO; do
                T=$(basename "$M" | tr '[:upper:]' '[:lower:]')
                echo "===== $(basename "$CAM"): $M ====="
                wytrap classify --records "$BOXES" --output "$CAM/addax-$T-$VTAG-$DTAG$SUFFIX" \
                    --classifier addax --model "$M" --vocab "$VOCAB" --device cuda
            done ;;
          speciesnet)
            echo "===== $(basename "$CAM"): SpeciesNet + roll-up + geofence ====="
            wytrap classify --records "$BOXES" --output "$CAM/speciesnet-ens-$VTAG-$DTAG$SUFFIX" \
                --classifier speciesnet-ensemble --vocab "$VOCAB" --admin1 "$ADMIN1" --device cuda ;;
          *) echo "unknown model '$MODEL' (addax | speciesnet | none)"; exit 2 ;;
        esac
    done
done
echo "[reclassify] $N camera folder(s) with boxes; re-ran: $MODELS"

if [[ "${EVAL:-1}" == "1" && -f "$DATA_DIR/labels.json" ]]; then
    echo "===== eval: every model, all cameras pooled ====="
    wytrap eval --labels "$DATA_DIR/labels.json" --pred "$DATA_DIR/output" --vocab "$VOCAB" \
        | { grep -v "^loaded \|^run folder: " || true; }
    echo "[reclassify] eval in $DATA_DIR/output/eval/ (comparison.csv, confusion_matrices.png)"
fi
