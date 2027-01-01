"""Deterministic seed registration. No planner is imported or run to draw a case."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

if "." in __package__:
    from ..sim.scenarios import LAYOUTS, SCENARIOS, Scenario, make_scenario
else:
    from sim.scenarios import LAYOUTS, SCENARIOS, Scenario, make_scenario

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "frozen_test_manifest.json"
CHECKSUM = ROOT / "frozen_test_manifest.sha256"
COUNTS = {"dev": 6, "val": 6, "test": 96}
BASES = {"dev": 3_000_001, "val": 2_000_001, "test": 1_000_017}


@dataclass(frozen=True, slots=True)
class Case:
    """One independent test case or one crossed development/validation instance."""
    scenario: str
    n: int
    layout: str
    seed: int
    variant_index: int

    @property
    def key(self) -> str:
        return f"{self.scenario}-{self.n}-{self.layout}-{self.seed}"

    def build(self) -> Scenario:
        return make_scenario(self.scenario, self.seed, self.n, layout=self.layout,
                             variant_index=self.variant_index)


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical(data: Any) -> bytes:
    return json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()


def generate() -> dict[str, Any]:
    """All seeds preassigned before outcomes. No hash depends on timing or paths."""
    splits = {}
    for split, count in COUNTS.items():
        records = []
        for name in SCENARIOS:
            for n in (3, 5):
                for i in range(count):
                    seed = BASES[split] + (i if split == "val" else len(records))
                    layout = "triangle" if n == 3 else LAYOUTS[(i//3 + i + (2 if name == "S12" else 0)) % 3]
                    records.append(asdict(Case(name, n, layout, seed, i)))
        splits[split] = records
    out = dict(schema="usv-stf/1.0", version=1, generator="sim.scenarios.make_scenario",
               canonicalization="UTF-8, sorted keys, compact separators, omit sha256",
               counts_per_scenario_and_n=COUNTS, covariance_psd_tolerance=1e-12,
               physics_hz=200, refinement_hz=400, decision_ms=200, control_ms=20,
               dispatch_offsets_ms=[40, 100], delivery_offsets_ms=[100, 160],
               fleet_sizes=[3, 5], splits=splits)
    out["sha256"] = _sha(_canonical(out))
    return out


def _render(data: dict[str, Any]) -> bytes:
    # Human-readable one-record-per-line arrays, with a detached byte hash too.
    lines = ["{"]
    for k, value in data.items():
        if k != "splits":
            lines.append(f'  "{k}": {json.dumps(value, sort_keys=True)},')
    lines.append('  "splits": {')
    for split, records in data["splits"].items():
        lines.append(f'    "{split}": [')
        lines.append(",\n".join("      " + json.dumps(row) for row in records))
        lines.append("    ]" + ("" if split == "test" else ","))
    return ("\n".join(lines + ["  }", "}", ""])).encode()


def verify() -> dict[str, Any]:
    """Check both representations and regenerate the full seed assignment."""
    raw = MANIFEST.read_bytes()
    if CHECKSUM.read_text() != f"{_sha(raw)}  {MANIFEST.name}\n":
        raise ValueError("detached manifest checksum mismatch")
    data = json.loads(raw)
    digest = data.pop("sha256")
    if _sha(_canonical(data)) != digest or _render(generate()) != raw:
        raise ValueError("manifest differs from the locked seed assignment")
    data["sha256"] = digest
    seen: set[int] = set()
    for split, rows in data["splits"].items():
        ids = {Case(**obj).key for obj in rows}
        seeds = {r["seed"] for r in rows}
        if (len(ids) != len(rows) or len(rows) != 24*COUNTS[split] or seen & seeds
                or (split != "val" and len(seeds) != len(rows))):
            raise ValueError("duplicate case, wrong count or seed leakage")
        seen.update(seeds)
    return data


def cases(split: str, *, allow_test: bool = False) -> tuple[Case, ...]:
    """No implicit path to test, including from tuning scripts."""
    if split == "test" and not allow_test:
        raise PermissionError("explicit test release required")
    return tuple(Case(**r) for r in verify()["splits"][split])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="write once, never replace an existing lock")
    args = parser.parse_args()
    if args.create:
        payload = _render(generate())
        with MANIFEST.open("xb") as f:
            f.write(payload)
        with CHECKSUM.open("x") as f:
            f.write(f"{_sha(payload)}  {MANIFEST.name}\n")
    data = verify()
    print("payload SHA-256", data["sha256"])
    print("file SHA-256", CHECKSUM.read_text().strip())
    for name, rows in data["splits"].items():
        print(name, len(rows), "cases", len({r["seed"] for r in rows}), "distinct roots")


if __name__ == "__main__":
    main()

