"""Download an authenticated release using the local SHA256 allowlist."""
import argparse
import shutil
import tempfile
from pathlib import Path
from huggingface_hub import hf_hub_download
from weights import ROOT, MANIFEST, HASHES, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        for name in HASHES:
            dest = args.output / name
            if dest.exists():
                verify(dest)
                continue
            src = hf_hub_download(args.repo_id, name, revision=args.revision)
            staged = Path(tmp) / name
            shutil.copyfile(src, staged)
            verify(staged)
            staged.replace(dest)
    shutil.copyfile(MANIFEST, args.output / MANIFEST.name)


if __name__ == "__main__":
    main()
