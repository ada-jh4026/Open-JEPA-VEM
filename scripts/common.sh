set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DATA_DIR="${DATA_DIR:-$PWD/data}"
export PYTHONPATH="$PWD/src:$PWD/.vendor:$PWD/.vendor/LIBERO:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="$PWD/.libero_cfg"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
variants=v0_markov,local_visual_hybrid,local_prefix_hybrid,sg_vem_hybrid
