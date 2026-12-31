#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=result
if [[ $# -eq 2 && "$1" == --result-dir ]]; then
    out=$2
elif [[ $# -ne 0 ]]; then
    echo 'Usage: bash baseline/run.sh [--result-dir DIR]' >&2; exit 2
fi
for entry in predictions model.pt infer.py; do
    [[ ! -e "$out/$entry" ]] || { echo "Use a fresh --result-dir" >&2; exit 1; }
done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
bash env/fetch.sh
python baseline/configure.py
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
budget=${PCN_TIMEOUT_SECONDS:-93600}
[[ "$budget" =~ ^[1-9][0-9]{0,4}$ && "$budget" -le 93600 ]] || { echo 'Invalid budget' >&2; exit 1; }
exp="pcn_$(date +%Y%m%d_%H%M%S)_$$"
checkpoint="env/Hyper-PCN/experiments/Hyper_PCN/FrontierPCN/$exp/ckpt-best.pth"
status=0
(
    cd env/Hyper-PCN
    timeout --kill-after=30s "$budget" python -m torch.distributed.launch \
        --master_port="${MASTER_PORT:-13231}" --nproc_per_node=2 main.py \
        --launcher pytorch --sync_bn --config cfgs/FrontierPCN/Hyper_PCN.yaml \
        --exp_name "$exp" --val_freq 10 --val_interval 50 --num_workers 4 --seed 0
) || status=$?
if [[ "$status" -eq 124 ]]; then
    echo "Training time limit reached. Using the best completed validation." >&2
elif [[ "$status" -ne 0 ]]; then
    exit "$status"
fi
[[ -s "$checkpoint" ]] || { echo 'No validated checkpoint available' >&2; exit 1; }
echo "Exporting $checkpoint"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}
python baseline/infer.py --checkpoint "$checkpoint" --result-dir "$out"
