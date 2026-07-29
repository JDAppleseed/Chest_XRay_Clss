#!/usr/bin/env bash
set -euo pipefail

cxr_workspace_root="${CXR_WORKSPACE_ROOT:-/workspace}"
cxr_project_dir="${CXR_PROJECT_DIR:-${cxr_workspace_root}/chest-xray-cds-poc}"
cxr_venv_dir="${CXR_VENV_DIR:-${cxr_project_dir}/.venv-runpod}"
cxr_preflight_config="${CXR_PREFLIGHT_CONFIG:-${cxr_project_dir}/configs/full_train.yaml}"

if [[ "${cxr_workspace_root}" != "/workspace" ]]; then
  echo "CXR_WORKSPACE_ROOT must remain /workspace on RunPod." >&2
  exit 2
fi
if [[ ! -d "${cxr_project_dir}" ]]; then
  echo "Project directory is missing: ${cxr_project_dir}" >&2
  exit 2
fi
for cxr_command in python tmux nvidia-smi git; do
  if ! command -v "${cxr_command}" >/dev/null 2>&1; then
    echo "Pinned container is missing required command: ${cxr_command}" >&2
    exit 2
  fi
done

mkdir -p \
  "${cxr_workspace_root}/chest-xray14" \
  "${cxr_workspace_root}/cache/pip" \
  "${cxr_workspace_root}/cache/torch" \
  "${cxr_workspace_root}/backups" \
  "${cxr_project_dir}/artifacts/runpod"

export PIP_CACHE_DIR="${cxr_workspace_root}/cache/pip"
export TORCH_HOME="${cxr_workspace_root}/cache/torch"

if [[ ! -x "${cxr_venv_dir}/bin/python" ]]; then
  python -m venv --system-site-packages "${cxr_venv_dir}"
fi

source "${cxr_venv_dir}/bin/activate"
python -m pip install --upgrade pip
python -m pip install --requirement "${cxr_project_dir}/runpod/requirements-runpod.lock"
python -m pip install --no-deps --editable "${cxr_project_dir}"

cd "${cxr_project_dir}"
python scripts/runpod_preflight.py \
  --config "${cxr_preflight_config}" \
  --phase environment \
  --report "${cxr_project_dir}/artifacts/runpod/environment-preflight.json"

echo "RunPod bootstrap and environment preflight passed."
