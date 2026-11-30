#!/bin/bash
#SBATCH --job-name=mde-ablation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=11:00:00
#SBATCH --output=logs/%x-%j.out
# Trains and evaluates the four experiments one after another (never concurrently), from scratch, seed 0:
#   300-epoch cap, cosine LR, early stopping (patience 20 on val AbsRel).
# Idempotent: finished runs are skipped; an interrupted run resumes from last.pt. If the time budget runs out the
# job resubmits itself. Usage (from the repo root):
#   CACHE=/path/to/nyuv2_cache sbatch scripts/run_all.sbatch          # all four
#   CACHE=/path/to/nyuv2_cache EXPS="E0R E1R" sbatch scripts/run_all.sbatch
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}; cd "$ROOT"; mkdir -p logs
CACHE=${CACHE:-/scratch/$USER/nyuv2_cache}
EXPS=${EXPS:-"E0 E0R E1 E1R"}
BUDGET_H=${BUDGET_H:-10.6}          # leave margin below --time
declare -A DIR=([E0]=E0_baseline [E0R]=E0R_rnn_bilinear [E1]=E1_dysample [E1R]=E1R_rnn_dysample)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

for exp in $EXPS; do
    d=experiments/${DIR[$exp]}; out=$d/seed0; mkdir -p "$out"
    if [ ! -f "$out/TRAINING_DONE" ]; then
        left=$(python3 -c "print(max(0.3, $BUDGET_H - $SECONDS/3600))")
        python3 src/train.py --exp "$exp" --seed 0 --cache_dir "$CACHE" --out_dir "$out" \
            --epochs 300 --patience 20 --workers 6 --time_budget_h "$left" 2>&1 | tee -a "$d/train.log"
        rc=${PIPESTATUS[0]}
        if [ "$rc" -eq 3 ]; then echo "time budget reached during $exp; resubmitting"; sbatch --export=ALL "$ROOT/scripts/run_all.sbatch"; exit 0
        elif [ "$rc" -ne 0 ]; then echo "$exp training FAILED (rc=$rc)"; exit 1; fi
    fi
    [ -f "$out/EVAL_DONE" ] || python3 src/evaluate.py --exp "$exp" --run_dir "$out" --cache_dir "$CACHE" 2>&1 | tee -a "$d/eval.log"
done
python3 analysis/benchmark.py && python3 analysis/qualitative.py --cache_dir "$CACHE" && python3 analysis/compare.py
