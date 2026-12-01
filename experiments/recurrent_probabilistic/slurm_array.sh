#!/bin/bash
# Six full runs: two variants x three seeds, one GPU job at a time.
# Before submission, create the dedicated log directory:
#   mkdir -p /scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs
# Submit with: sbatch experiments/recurrent_probabilistic/slurm_array.sh
#SBATCH --job-name=recurrent-depth
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5%1
#SBATCH --output=/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs/%x-%A_%a.out
#SBATCH --error=/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs/%x-%A_%a.err

set -euo pipefail
SUBMIT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
if [[ -f "${SUBMIT_DIR}/slurm_one.sh" ]]; then
  SCRIPT_DIR=${SUBMIT_DIR}
elif [[ -f "${SUBMIT_DIR}/experiments/recurrent_probabilistic/slurm_one.sh" ]]; then
  SCRIPT_DIR=${SUBMIT_DIR}/experiments/recurrent_probabilistic
else
  echo "ERROR: cannot locate slurm_one.sh from SLURM_SUBMIT_DIR=${SUBMIT_DIR}" >&2
  exit 2
fi
TASK=${SLURM_ARRAY_TASK_ID}
if (( TASK % 2 == 0 )); then
  export VARIANT=control
else
  export VARIANT=recurrent
fi
export SEED=$((TASK / 2))
export EPOCHS=${EPOCHS:-25}
exec bash "${SCRIPT_DIR}/slurm_one.sh"
