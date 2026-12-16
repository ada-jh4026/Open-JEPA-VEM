"""The release manifest in Git is authoritative, independent of the Hub."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/SHA256SUMS.txt"
HASHES = {name: digest for digest, name in (line.split() for line in MANIFEST.read_text().splitlines())}
if set(HASHES) != {"local_prefix_hybrid.pt", "local_visual_hybrid.pt", "v0_markov.pt", "sg_vem_hybrid.pt"}:
    raise ValueError("Unexpected release manifest")


def verify(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            sha.update(chunk)
    if sha.hexdigest() != HASHES[path.name]:
        raise ValueError(f"Checksum mismatch for {path.name}")
    print("OK", path.name)
