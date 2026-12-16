#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
python -m pip install -r requirements.txt
mkdir -p .vendor "$LIBERO_CONFIG_PATH"
if [[ ! -d .vendor/LIBERO/.git ]]; then
  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git .vendor/LIBERO
fi
git -C .vendor/LIBERO checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
python - <<'PY'
from pathlib import Path
import os, shutil, yaml, importlib.util
root = Path(".vendor/LIBERO/libero/libero").resolve()
data = Path(os.environ["DATA_DIR"]).resolve()
cfg = {k:str(root/k) for k in ("bddl_files","init_states","assets")}
cfg.update(benchmark_root=str(root), datasets=str(data))
Path(".libero_cfg/config.yaml").write_text(yaml.safe_dump(cfg))
dst = Path(".vendor/robosuite")
if not dst.exists():
    shutil.copytree(Path(importlib.util.find_spec("robosuite").origin).parent,dst)
p = dst/"utils/binding_utils.py"
p.write_text(p.read_text().replace("joint_type = self.jnt_type[joint_id]", "joint_type = mujoco.mjtJoint(int(self.jnt_type[joint_id]))"))
if len(list((data/"libero_10").glob("*.hdf5"))) < 10:
    from huggingface_hub import snapshot_download
    snapshot_download("yifengzhu-hf/LIBERO-datasets",repo_type="dataset",local_dir=data,allow_patterns=["libero_10/*.hdf5"])
assert len(list((data/"libero_10").glob("*.hdf5"))) == 10
PY
