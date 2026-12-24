"""Offline verification of released inputs, derived results and regression tests."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = [
    ("corpus/summarize.py",),
    ("evidence/check.py",),
    ("validation/score.py",),
    ("validation/paired.py",),
    ("controls/replay.py",),
    ("reproduce.py",),
    ("mirror.py",),
    ("orientation.py",),
    ("-m", "unittest", "discover", "-s", "tests", "-v"),
]


def check_inputs():
    checked = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or path in checked:
            raise ValueError(f"Invalid input path: {name}")
        content = path.read_bytes()
        if path.suffix in (".json", ".csv"):
            content = content.replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        checked.add(path)
    if not checked:
        raise ValueError("Empty data manifest")
    print(f"Verified {len(checked)} input files.", flush=True)


def main():
    check_inputs()
    for task in TASKS:
        print("\n$ python", *task, flush=True)
        subprocess.run([sys.executable, "-B", *task], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
