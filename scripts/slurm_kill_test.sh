#!/bin/bash
# Run the whole kill test (v2) as one Slurm job: fit -> check_handoff -> kill test -> analyze.
#
#   sbatch scripts/slurm_kill_test.sh                 # from the repo folder, on the login node
#   squeue -u $USER                                   # is it waiting (PD) or running (R)?
#   tail -f kill-test-<jobid>.log                     # watch it (Ctrl+C stops watching, not the job)
#
# Big temporary files go on the compute machine's own disk; results are copied to results/v2/
# in this repo at the end, even if a step fails.
# Optional settings (pass before sbatch, e.g. `VENV=~/kt-env PAIR=1.7b-4b sbatch ...`):
#   VENV  python virtual environment to activate     PAIR  model pair (default 0.6b-1.7b)
#
#SBATCH --job-name=kill-test
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=kill-test-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
REPO=$(pwd)
PAIR=${PAIR:-0.6b-1.7b}
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"
python3 -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see a GPU'; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))"
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}" 2>/dev/null \
         || nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
GPU_MB=${GPU_MB//[^0-9]/}
echo "GPU memory: ${GPU_MB} MiB"
if [ "$GPU_MB" -lt 11000 ]; then
    echo "This GPU has under 11 GB; the kill test needs ~10 GB for the $PAIR pair. Stopping."
    echo "Options: ask for 2 GPUs and split the models (--devices cuda:0,cuda:1), or use a bigger GPU."
    exit 1
fi

# No internet on the compute machine? Then use files saved beforehand on the login node:
#   python3 scripts/download_data.py --out data/
#   huggingface-cli download Qwen/Qwen3-0.6B && huggingface-cli download Qwen/Qwen3-1.7B
FIT_DATA=(); COQA=()
if [ -f data/coqa_validation.json ] && [ -f data/calib.txt ]; then
    echo "using local data/ files and the cached models (offline mode)"
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    FIT_DATA=(--calib-text-file data/calib.txt); COQA=(--coqa-file data/coqa_validation.json)
fi

WORK="${SLURM_TMPDIR:-/tmp}/kt-$USER-${SLURM_JOB_ID:-$$}"
mkdir -p "$WORK"
FREE_GB=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')
N_CALIB=64
if [ "$FREE_GB" -lt 22 ]; then N_CALIB=32; fi   # 64 texts need ~19 GB of temporary disk
echo "temporary folder $WORK ($FREE_GB GB free) -> $N_CALIB calibration texts"

save_results() {   # runs when the job ends, even after an error
    mkdir -p "$REPO/results/v2"
    cp "$WORK"/run/results_v2.jsonl* "$WORK"/run/handoff_report.json "$WORK"/run/fit_report_*.json \
       "$WORK"/run/run_config.json "$REPO/results/v2/" 2>/dev/null || true
    if [ -d "$WORK/run/analysis_v2" ]; then
        mkdir -p "$REPO/results/v2/analysis" && cp -r "$WORK/run/analysis_v2/." "$REPO/results/v2/analysis/"
    fi
    rm -rf "$WORK"
    echo "== results copied to results/v2/ ($(date))"
}
trap save_results EXIT

echo "== 1/4 fit the translators"
python3 scripts/fit_mapper.py --pair "$PAIR" --group-size 2 --n-calib "$N_CALIB" \
    --cache-dir "$WORK/cache" --out "$WORK/run" ${FIT_DATA[@]+"${FIT_DATA[@]}"}
echo "== 2/4 single-handoff check"
python3 scripts/check_handoff.py --run "$WORK/run" --mapper-dtype bfloat16 ${COQA[@]+"${COQA[@]}"}
echo "== 3/4 kill test (20 chats x ~60 turns x 6 versions)"
python3 scripts/run_kill_test.py --run "$WORK/run" --mapper-dtype bfloat16 --results results_v2.jsonl ${COQA[@]+"${COQA[@]}"}
echo "== 4/4 analysis"
python3 scripts/analyze.py --run "$WORK/run" --results results_v2.jsonl
