"""Offline integrity check. No simulation, evaluation, network or hardware access."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "usv_stf_v2"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path: Path, expected: str) -> None:
    if not path.is_file() or digest(path) != expected:
        raise SystemExit(f"Missing or modified: {path.relative_to(ROOT)}")


def main() -> None:
    lines = (ROOT / "SNAPSHOT.sha256").read_text().splitlines()
    for line in lines:
        sha, name = line.split("  ", 1)
        check(ROOT / name, sha)
    exp = PROJECT / "experiments"
    lock = json.loads((exp / "baseline_validation/freeze.json").read_text())
    for name, sha in lock["sources"].items():
        check(PROJECT / name, sha)
    reg = exp / "frozen_test_manifest.json"
    check(reg, reg.with_suffix(".sha256").read_text().split()[0])
    history = json.loads((PROJECT / "theory/verification_results.json").read_text())
    for name, sha in history["audit_sha256"].items():
        check(ROOT / "oe_v65/results" / name, sha)
    print(f"Verified {len(lines)} snapshot files, {len(lock['sources'])} validation sources and the frozen manifest.")
    field = ROOT / "USV_v4_field"
    if not (field / ".git").exists():
        print("Optional field submodule absent. Run git submodule update --init for the field probe.")
        return
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=field, text=True).strip()
    if rev != "2773b465efd4029819ad52ddbd00bbd1b7cc6a15":
        raise SystemExit("Unexpected field submodule commit")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=field):
        raise SystemExit("Field submodule has local changes")
    print("Field commit and worktree verified.")


if __name__ == "__main__":
    main()
