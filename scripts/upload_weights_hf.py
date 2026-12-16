"""Publish only the four original, checksum-verified checkpoints and metadata."""
import argparse
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd
from weights import ROOT, MANIFEST, HASHES, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--directory", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--private", action="store_true", help="Only affects new repositories")
    args = parser.parse_args()
    files = {name: args.directory / name for name in HASHES}
    for path in files.values():
        verify(path)
    files.update({"SHA256SUMS.txt": MANIFEST, "README.md": ROOT / "HF_MODEL_CARD.md"})
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in files.items()]
    if args.dry_run:
        print("Local verification only", list(files))
        return
    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    print(api.create_commit(repo_id=args.repo_id, operations=ops, commit_message="Release SG-VEM LIBERO-10 checkpoints"))


if __name__ == "__main__":
    main()
