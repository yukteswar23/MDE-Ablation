#!/bin/bash
# One Slurm allocation; run all two-variant x three-seed experiments serially.
# This avoids creating separate Slurm array task records.
#SBATCH --job-name=recurrent-depth
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs/%x-%j.out
#SBATCH --error=/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs/%x-%j.err

set -euo pipefail
SUBMIT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
if [[ -f "${SUBMIT_DIR}/train.py" ]]; then
  SCRIPT_DIR=${SUBMIT_DIR}
elif [[ -f "${SUBMIT_DIR}/experiments/recurrent_probabilistic/train.py" ]]; then
  SCRIPT_DIR=${SUBMIT_DIR}/experiments/recurrent_probabilistic
else
  echo "ERROR: cannot locate train.py from SLURM_SUBMIT_DIR=${SUBMIT_DIR}" >&2
  exit 2
fi
EPOCHS=${EPOCHS:-25}
OBJECTIVE=${OBJECTIVE:-probabilistic_nll}
if [[ "${OBJECTIVE}" != "probabilistic_nll" && "${OBJECTIVE}" != "l1_depth" ]]; then
  echo "ERROR: OBJECTIVE must be probabilistic_nll or l1_depth (got ${OBJECTIVE})" >&2
  exit 2
fi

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
DATA_ROOT=${DATA_ROOT:-/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/nyu}

for SEED in 0 1 2; do
  for VARIANT in control recurrent; do
    echo "Starting ${VARIANT}, seed ${SEED} at $(date -Is)"
    if [[ "${OBJECTIVE}" == "probabilistic_nll" ]]; then
      RUN_NAME=${VARIANT}_seed${SEED}
    else
      RUN_NAME=${OBJECTIVE}_${VARIANT}_seed${SEED}
    fi
    "${PYTHON_BIN}" -u "${SCRIPT_DIR}/train.py" \
      --variant "${VARIANT}" \
      --objective "${OBJECTIVE}" \
      --data-root "${DATA_ROOT}" \
      --seed "${SEED}" \
      --epochs "${EPOCHS}" \
      --run-name "${RUN_NAME}"
  done
done

echo "All six ${OBJECTIVE} runs completed at $(date -Is)"
