#!/bin/bash
# Submit with: VARIANT=control SEED=0 sbatch experiments/recurrent_probabilistic/slurm_one.sh
# All generated checkpoints and run records go to the dedicated scratch root.
#SBATCH --job-name=recurrent-depth
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs/%x-%j.out
#SBATCH --error=/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs/%x-%j.err

set -euo pipefail
MODULE_INIT=/opt/ohpc/admin/lmod/lmod/init/bash
if [[ -r "${MODULE_INIT}" ]]; then
  source "${MODULE_INIT}" || echo "WARN: could not source ${MODULE_INIT}; trying the configured Python environment" >&2
fi
if type module >/dev/null 2>&1; then
  module load python || echo "WARN: 'module load python' failed; trying the configured Python environment" >&2
else
  echo "WARN: module command is unavailable; trying the configured Python environment" >&2
fi
VENV_ACTIVATE=${VENV_ACTIVATE:-/home/haridas.mahato.ug24/.venv/bin/activate}
if [[ -r "${VENV_ACTIVATE}" ]]; then
  source "${VENV_ACTIVATE}"
else
  echo "WARN: virtual-environment activation file not found: ${VENV_ACTIVATE}" >&2
fi

SUBMIT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
if [[ -f "${SUBMIT_DIR}/train.py" ]]; then
  SCRIPT_DIR=${SUBMIT_DIR}
elif [[ -f "${SUBMIT_DIR}/experiments/recurrent_probabilistic/train.py" ]]; then
  SCRIPT_DIR=${SUBMIT_DIR}/experiments/recurrent_probabilistic
else
  echo "ERROR: cannot locate train.py from SLURM_SUBMIT_DIR=${SUBMIT_DIR}" >&2
  exit 2
fi
VARIANT=${VARIANT:-control}
SEED=${SEED:-0}
EPOCHS=${EPOCHS:-25}
DATA_ROOT=${DATA_ROOT:-/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/nyu}

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
VENV_PYTHON="${VENV_ACTIVATE%/activate}/python"
if [[ -x "${VENV_PYTHON}" ]]; then
  PYTHON_BIN=${VENV_PYTHON}
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN=$(command -v python3)
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN=$(command -v python)
else
  echo "ERROR: neither python3 nor python is available after module/venv setup" >&2
  exit 127
fi

echo "Using Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" -c 'import torch; print("PyTorch", torch.__version__, "CUDA available:", torch.cuda.is_available())'
"${PYTHON_BIN}" -u "${SCRIPT_DIR}/train.py" \
  --variant "${VARIANT}" \
  --data-root "${DATA_ROOT}" \
  --seed "${SEED}" \
  --epochs "${EPOCHS}" \
  --run-name "${VARIANT}_seed${SEED}"
