#!/bin/bash
# One short GPU allocation measures saved checkpoints; it does not train.
# Override --gres / --partition on sbatch to benchmark another available GPU type.
#SBATCH --job-name=depth-bench
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs/benchmark-%j.out
#SBATCH --error=/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs/benchmark-%j.err

set -euo pipefail
SUBMIT_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
if [[ -f "${SUBMIT_DIR}/benchmark.py" ]]; then
  SCRIPT_DIR=${SUBMIT_DIR}
elif [[ -f "${SUBMIT_DIR}/experiments/recurrent_probabilistic/benchmark.py" ]]; then
  SCRIPT_DIR=${SUBMIT_DIR}/experiments/recurrent_probabilistic
else
  echo "ERROR: cannot locate benchmark.py from SLURM_SUBMIT_DIR=${SUBMIT_DIR}" >&2
  exit 2
fi

MODULE_INIT=/opt/ohpc/admin/lmod/lmod/init/bash
if [[ -r "${MODULE_INIT}" ]]; then
  source "${MODULE_INIT}" || echo "WARN: could not source ${MODULE_INIT}" >&2
fi
if type module >/dev/null 2>&1; then
  module load python || echo "WARN: module load python failed; trying the configured virtual environment" >&2
fi
VENV_ACTIVATE=${VENV_ACTIVATE:-/home/haridas.mahato.ug24/.venv/bin/activate}
if [[ -r "${VENV_ACTIVATE}" ]]; then
  source "${VENV_ACTIVATE}"
fi
VENV_PYTHON="${VENV_ACTIVATE%/activate}/python"
if [[ -x "${VENV_PYTHON}" ]]; then
  PYTHON_BIN=${VENV_PYTHON}
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN=$(command -v python3)
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN=$(command -v python)
else
  echo "ERROR: neither python3 nor python is available" >&2
  exit 127
fi

echo "Host: $(hostname)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "WARN: nvidia-smi unavailable; PyTorch device metadata will still be recorded" >&2
fi
echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "available", torch.cuda.is_available()); print("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'
OBJECTIVE=${OBJECTIVE:-probabilistic_nll}
"${PYTHON_BIN}" -u "${SCRIPT_DIR}/benchmark.py" --objective "${OBJECTIVE}" --warmup 30 --runs 150
"${PYTHON_BIN}" -u "${SCRIPT_DIR}/report.py" --objective "${OBJECTIVE}"
