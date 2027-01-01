"""Equal-budget, validation-only selection and deterministic offline replay.

No split or seed argument exists. From the project directory run
  ../.venv/bin/python -m experiments.tune_baselines --jobs 16 --out <new directory>
with single-thread BLAS. --verify checks the evidence, --replay recomputes
every selected validation episode on the same public interface.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Iterable

import numpy as np
from numpy.typing import NDArray

from .manifest import Case, MANIFEST
if "." in __package__:
    from ..baselines import BASELINES, make_baseline
    from ..baselines.presets import PRESETS
    from ..sim.harness import run_episode
else:
    from baselines import BASELINES, make_baseline
    from baselines.presets import PRESETS
    from sim.harness import run_episode

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_DIGEST = "b3339eae6002857d3595d5e2b055406d75c58295321f8ef2e6e7a77097170017"
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
SPLIT = "val"
NAMES = tuple(BASELINES)
TIMINGS = ("decision", "transaction", "dispatch")
Row = dict[str, Any]
Ns = NDArray[np.int64]
Run = tuple[Row, dict[str, Ns]]


def validation_cases() -> tuple[Case, ...]:
    """Parse just the registered validation array. Stop before the next split."""
    raw = []
    with MANIFEST.open("rb") as f:
        for line in f:
            if line == b'    "val": [\n':
                break
        for line in f:
            if line.startswith(b"    ]"):
                break
            raw.append(line)
    if hashlib.sha256(b"".join(raw)).hexdigest() != VALIDATION_DIGEST:
        raise ValueError("validation array changed")
    rows = tuple(Case(**json.loads(line.strip().rstrip(b","))) for line in raw)
    expected = {(f"S{s}", n, 2_000_001+i, i) for s in range(1, 13)
                for n in (3, 5) for i in range(6)}
    if len(rows) != 144 or {(c.scenario, c.n, c.seed, c.variant_index) for c in rows} != expected:
        raise ValueError("incomplete validation assignment")
    return rows


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources() -> dict[str, str]:
    """Hash every executable dependency, plus the predeclared selection rule."""
    files = [ROOT/"sim"/"_kernel.cpp", Path(__file__).resolve(),
             ROOT/"experiments"/"manifest.py", ROOT/"experiments"/"experiment_protocol.md",
             ROOT/"baselines"/"baseline_protocol.md"]
    for folder in (ROOT/"sim", ROOT/"baselines"):
        files.extend(p for p in folder.glob("*.py") if p.name != "selection.py")
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def pin(workers: Any) -> None:
    """Assign one logical CPU for the whole worker lifetime."""
    cpu = workers.get()
    os.sched_setaffinity(0, {cpu})
    if os.sched_getaffinity(0) != {cpu}:
        raise RuntimeError("could not pin worker")


def hardware(jobs: int) -> Row:
    if any(os.environ.get(key) != "1" for key in THREADS):
        raise ValueError("set OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1 before launch")
    allowed = sorted(os.sched_getaffinity(0))
    if not 1 <= jobs <= min(len(allowed), 32):
        raise ValueError("worker count outside allowed CPU budget")
    # Prefer distinct physical cores before hyperthreads.
    groups: dict[str, list[int]] = {}
    for cpu in allowed:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        key = topology.read_text().strip() if topology.exists() else str(cpu)
        groups.setdefault(key, []).append(cpu)
    cpus = [row[0] for row in groups.values()]+[c for row in groups.values() for c in row[1:]]
    model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    return dict(cpu=model, cpus=cpus[:jobs], workers=jobs, python=platform.python_version(),
                numpy=np.__version__, platform=platform.platform(),
                compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                env={key: os.environ[key] for key in THREADS}, start_load=os.getloadavg())


def _ns(values: Iterable[float]) -> Ns:
    return np.fromiter((round(x*1_000_000) for x in values), dtype=np.int64)


def _finite(value: float) -> float | str:
    return float(value) if math.isfinite(value) else ""


def _one(task: tuple[int, Case, tuple[tuple[str, int], ...]]) -> list[Run]:
    """One paired case on a single CPU. No case handle is provided to decide."""
    index, c, roster = task
    if not 2_000_001 <= c.seed <= 2_000_006 or c not in validation_cases():
        raise PermissionError("validation case required")
    case = c.build()
    rows = []
    # Balanced cyclic order avoids putting a particular controller first on
    # every case. All workers see every method for their assigned cases.
    shift = index % len(roster)
    for name, preset in roster[shift:]+roster[:shift]:
        planner = make_baseline(name, preset)
        result = run_episode(case, planner, record=True)
        trace = result.trace
        if trace is None:
            raise RuntimeError("missing physical tape")
        timings = dict(decision=_ns(result.latency_ms), transaction=_ns(trace.transaction_ms),
                       dispatch=_ns(event.cost_ms for event in trace.dispatches))
        digest = hashlib.sha256()
        for a in (trace.states, trace.traffic_xy, trace.raw, trace.applied, trace.issued,
                  trace.duration_s):
            digest.update(a.tobytes(order="C"))
        for cmd in trace.commands:
            digest.update(np.asarray(cmd.velocity_en_mps, dtype="<f8").tobytes())
        if trace.input_hashes:
            digest.update(trace.input_hashes[-1].encode())
        row = dict(case=c.key, scenario=c.scenario, seed=c.seed, n=c.n, layout=c.layout,
                   variant=case.variant, method=name, preset=preset, status=result.status,
                   margin=int(result.margin_complete), recovered=int(result.success),
                   impact=int(result.contact is not None), survived=int(result.survived),
                   contact=result.contact.kind if result.contact else "",
                   stop=result.stop_reason or "", exception=trace.exception or "",
                   progress=result.progress, elapsed_s=result.elapsed_s, horizon_s=case.duration_s,
                   restricted_s=result.elapsed_s if result.margin_complete else case.duration_s,
                   min_peer_gap_m=_finite(result.min_peer_gap_m),
                   min_bank_gap_m=_finite(result.min_bank_gap_m),
                   min_traffic_gap_m=_finite(result.min_traffic_gap_m),
                   min_static_gap_m=_finite(result.min_static_gap_m),
                   max_speed_mps=result.max_speed_mps, max_yaw_radps=result.max_yaw_rate_radps,
                   formation_rms_m=result.formation_rms_m, effort_j=result.energy_j,
                   jerk=result.applied_jerk_rms, raw_jerk=result.raw_jerk_rms,
                   first_entry_s=result.first_entry_s, tail_exit_s=result.tail_exit_s,
                   dwell_s=result.recovery_dwell_s, digest=digest.hexdigest(),
                   cpu=next(iter(os.sched_getaffinity(0))), setup_ms=result.setup_ms,
                   late=result.deadline_misses,
                   **{k+"_count": len(v) for k, v in timings.items()},
                   **{k: getattr(planner, k, "") for k in
                      ("traps", "elastic_steps", "ifds_updates", "qp_failures",
                       "max_peer_slack", "min_predicted_peer", "searches", "blocked", "waits")})
        rows.append((row, timings))
    return rows


def quantiles(data: NDArray[np.float64]) -> Row:
    if not len(data):
        return dict(count=0)
    p50, p95, p99 = np.percentile(data, [50., 95., 99.])
    return dict(count=len(data), p50_ms=float(p50), p95_ms=float(p95),
                p99_ms=float(p99), max_ms=float(data.max()),
                above_50ms=int((data > 50.).sum()))


def stats(sample: list[Run]) -> Row:
    """Retain all attempts. Percentiles pool the raw calls, not case percentiles."""
    rows = [row for row, _ in sample]
    count = len(rows)
    out = {key: sum(int(r[key]) for r in rows)
           for key in ("margin", "recovered", "impact", "survived", "late")}
    out.update(attempts=count, stops=sum(bool(r["stop"]) for r in rows),
               exceptions=sum(bool(r["exception"]) for r in rows),
               mean_progress=math.fsum(float(r["progress"]) for r in rows)/count,
               restricted_s=math.fsum(float(r["restricted_s"]) for r in rows),
               setup=quantiles(np.asarray([float(r["setup_ms"]) for r in rows])))
    for name in TIMINGS:
        data = np.concatenate([record[name] for _, record in sample])
        out[name] = quantiles(data*1e-6)
    return out


def selection_key(summary: Row, preset: int) -> tuple[int, int, int, float, int]:
    """Predeclared lexicographic order. Smaller tuples are preferred."""
    return (-summary["margin"], summary["impact"], -summary["recovered"],
            summary["restricted_s"], preset)


def summarize(runs: list[Run]) -> Row:
    expected = {(c.key, method, k) for c in validation_cases() for method in NAMES for k in range(4)}
    observed = {(r["case"], r["method"], int(r["preset"])) for r, _ in runs}
    if expected != observed or len(expected) != len(runs):
        raise ValueError("missing, duplicate or unregistered validation outcome")
    summary: Row = {"split": SPLIT, "attempts": len(runs), "selected": {}, "methods": {}}
    for name in NAMES:
        configurations = {}
        for k in range(4):
            block = [(r, t) for r, t in runs if r["method"] == name and int(r["preset"]) == k]
            configurations[str(k)] = dict(
                parameters=PRESETS[name][k], pooled=stats(block),
                **{str(n): stats([(r, t) for r, t in block if int(r["n"]) == n]) for n in (3, 5)})
        chosen = min(range(4), key=lambda k: selection_key(configurations[str(k)]["pooled"], k))
        summary["selected"][name] = chosen
        summary["methods"][name] = configurations
    return summary


def _run(info: Row, selected: dict[str, int] | None = None) -> list[Run]:
    cases = validation_cases()
    if set(NAMES) != PRESETS.keys() or {len(v) for v in PRESETS.values()} != {4}:
        raise ValueError("unexpected preset roster")
    pairs = tuple(selected.items()) if selected else tuple((m, k) for k in range(4) for m in NAMES)
    context = mp.get_context("fork")
    queue = context.Queue()
    for cpu in info["cpus"]:
        queue.put(cpu)
    tasks = [(i, c, pairs) for i, c in enumerate(cases)]
    # Schedule long missions first without looking at controller outcomes.
    tasks.sort(key=lambda task: task[1].scenario not in {"S3", "S6", "S7"})
    runs = []
    started = time.monotonic()
    with context.Pool(info["workers"], initializer=pin, initargs=(queue,)) as pool:
        for j, block in enumerate(pool.imap_unordered(_one, tasks), 1):
            runs.extend(block)
            if j == 1 or j % 6 == 0:
                print(f"{j:3}/{len(tasks)} cases, {len(runs):4} attempts in "
                      f"{time.monotonic()-started:.1f}s", flush=True)
    queue.close()
    runs.sort(key=lambda pair: (pair[0]["method"], pair[0]["preset"], pair[0]["case"]))
    return runs


def _json(path: Path, payload: Row) -> None:
    with path.open("x") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")


def save(out: Path, runs: list[Run], info: Row) -> None:
    summary = summarize(runs)
    _json(out/"summary.json", summary)
    with (out/"episodes.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0][0]))
        writer.writeheader()
        for row, _ in runs:
            writer.writerow(row)
    raw = {name: np.concatenate([t[name] for _, t in runs]) for name in TIMINGS}
    np.savez_compressed(out/"timing_ns.npz", **raw)
    _json(out/"host.json", info)
    selected = summary["selected"]
    code = '"""Frozen pooled validation choices. Generated by experiments.tune_baselines."""\n'
    code += "SELECTED: dict[str, int] = " + json.dumps(selected, indent=4)+"\n"
    with (out/"selection.py").open("x") as f:
        f.write(code)
    payloads = ("freeze.json", "episodes.csv", "summary.json", "timing_ns.npz", "host.json", "selection.py")
    _json(out/"sha256.json", {p: sha(out/p) for p in payloads})


def verify(out: Path) -> tuple[list[Run], Row]:
    """Independently reconstruct the grid ranks and every pooled latency tail."""
    digests = json.loads((out/"sha256.json").read_text())
    if any(sha(out/name) != expected for name, expected in digests.items()):
        raise ValueError("validation evidence failed integrity check")
    frozen = json.loads((out/"freeze.json").read_text())
    if frozen["sources"] != sources() or frozen["validation_sha256"] != VALIDATION_DIGEST:
        raise ValueError("frozen inputs or code changed")
    rows = list(csv.DictReader(io.StringIO((out/"episodes.csv").read_text())))
    with np.load(out/"timing_ns.npz", allow_pickle=False) as values:
        data = {key: values[key] for key in TIMINGS}
    starts = dict.fromkeys(TIMINGS, 0)
    trials = []
    lookup = {c.key: c for c in validation_cases()}
    for row in rows:
        case = lookup[row["case"]]
        if (case.seed != int(row["seed"]) or case.n != int(row["n"])
                or case.scenario != row["scenario"] or case.layout != row["layout"]):
            raise ValueError("validation key mismatch")
        numbers = {}
        for k in TIMINGS:
            length = int(row[k+"_count"])
            numbers[k] = data[k][starts[k]:starts[k]+length]
            starts[k] += length
            if len(numbers[k]) != length or np.any(numbers[k] < 0):
                raise ValueError("corrupt timing array")
        if (int(row["late"]) != int((numbers["decision"] > 50_000_000).sum())
                or int(row["impact"])+int(row["survived"]) != 1
                or int(row["margin"]) > int(row["recovered"])
                or int(row["recovered"]) > int(row["survived"])):
            raise ValueError("inconsistent validation episode")
        trials.append((row, numbers))
    if any(v != len(data[k]) for k, v in starts.items()):
        raise ValueError("unmatched timing samples")
    summary = summarize(trials)
    if summary != json.loads((out/"summary.json").read_text()):
        raise ValueError("summary differs from complete raw grid")
    return trials, summary


def replay(out: Path, jobs: int) -> None:
    """Selected-arm reproducibility check. Exclude nondeterministic wall times."""
    records, summary = verify(out)
    chosen = summary["selected"]
    old = {(r["case"], r["method"]): r for r, _ in records
           if int(r["preset"]) == chosen[r["method"]]}
    repeated = _run(hardware(jobs), chosen)
    if len(repeated) != len(old):
        raise ValueError("missing selected-arm replay")
    for r, _ in repeated:
        previous = old[r["case"], r["method"]]
        for key in ("digest", "status", "impact", "margin", "elapsed_s", "progress"):
            if str(r[key]) != previous[key]:
                raise ValueError(f"replay mismatch {r['case']} {r['method']} {key}")
    print(f"{len(repeated)} selected attempts replayed with identical physical, command and input digests")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT/"experiments"/"baseline_validation")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    out = args.out
    if args.replay:
        replay(out, args.jobs)
        return
    if not args.verify:
        info = hardware(args.jobs)
        lock = dict(utc=datetime.now(timezone.utc).isoformat(), split=SPLIT,
                    validation_sha256=VALIDATION_DIGEST, sources=sources(), grid=PRESETS,
                    roster=[c.key for c in validation_cases()], budget_ms=50, timing="offline")
        out.mkdir(parents=True, exist_ok=False)
        _json(out/"freeze.json", lock)
        start = time.monotonic()
        records = _run(info)
        info.update(wall_s=time.monotonic()-start, end_load=os.getloadavg())
        if lock["sources"] != sources():
            raise ValueError("code changed during validation")
        save(out, records, info)
    _, summary = verify(out)
    print(f"Verified {summary['attempts']} validation attempts")
    for m, k in summary["selected"].items():
        item = summary["methods"][m][str(k)]
        groups = [f"N={n} margin {item[n]['margin']}/72, impact {item[n]['impact']}/72, "
                  f"P95 {item[n]['decision']['p95_ms']:.3f} ms" for n in ("3", "5")]
        print(m, k, *groups)


if __name__ == "__main__":
    main()

