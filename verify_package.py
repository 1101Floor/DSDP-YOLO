"""Offline integrity check for the release tree. Requires only the Python standard library."""

import hashlib
from pathlib import Path


def verify(folder):
    root = Path(folder).resolve()
    seen = set()
    for entry in (root / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        checksum, name = entry.split("  ", 1)
        file = (root / name).resolve()
        if root not in file.parents or file in seen:
            raise ValueError(f"Invalid entry {name}")
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Missing or changed release file: {name}")
        seen.add(file)
    if not seen:
        raise ValueError("Empty manifest")
    return len(seen)


if __name__ == "__main__":
    print("Verified", verify(Path(__file__).parent), "release files.")
