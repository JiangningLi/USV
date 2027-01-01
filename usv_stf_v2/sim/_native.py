"""Checked C ABI for the offline RK4 and simultaneous swept-disk kernel."""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
from functools import lru_cache
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .geometry import edges
from .types import ChannelMap

Array = NDArray[np.float64]
FLAGS = ("-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared", "-Wall", "-Wextra")


@lru_cache(None)
def load_kernel() -> Any:
    """Build at most once per source revision, before measuring planner timing."""
    src = Path(__file__).with_name("_kernel.cpp")
    key = hashlib.sha256(src.read_bytes() + repr(FLAGS).encode()).hexdigest()[:20]
    folder = src.parent / ".build"
    folder.mkdir(exist_ok=True)
    lib = folder / f"plant-{key}.so"
    with (folder / "compile.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not lib.is_file():
            temp = lib.with_suffix(".tmp")
            subprocess.run(["g++", *FLAGS, str(src), "-o", str(temp)], check=True,
                           env={**os.environ, "TMPDIR": str(folder.resolve())})
            temp.replace(lib)
    binding = ctypes.CDLL(str(lib))
    fn = binding.stf_advance
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_double] * 3 + [ctypes.c_void_p] * 9
    binding.stf_bypass.restype = ctypes.c_int
    binding.stf_bypass.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 11
    return binding


def survey_edges(chart: ChannelMap | None) -> Array:
    """Flatten rings as [B,6] endpoints, kind, boundary or exclusion ID."""
    if chart is None:
        return np.empty((0, 6))
    result = [(*a, *b, 0, j) for j, (a, b) in enumerate(edges(chart.outer_en_m))]
    for j, polygon in enumerate(chart.static_exclusions_en_m):
        result.extend((*a, *b, 1, j) for a, b in edges(polygon))
    return np.asarray(result, dtype=np.float64)


class Kernel:
    """Bounded writer for [P+1,N,8] states and [P,13] per-step measurements."""

    def __init__(self, state: Array, rows: Array, traffic: Array, radii: Array,
                 tr: Array, boundary: Array, hydro: Array, env: Array, rate: int,
                 c0: float) -> None:
        self.n, self.m, self.b = len(radii), len(tr), len(boundary)
        n, m, b = self.n, self.m, self.b
        self.capacity = len(state) - 1
        p = self.capacity
        if (rate not in (200, 400) or p < 1 or n < 1 or not state.flags.writeable
                or not rows.flags.writeable or not np.isfinite(c0) or c0 < 0):
            raise ValueError("invalid integration profile or read-only buffer")
        for value, shape in ((state, (p + 1, n, 8)), (rows, (p, 13)), (traffic, (p + 1, m, 2)),
                             (radii, (n,)), (tr, (m,)), (boundary, (b, 6)), (hydro, (n, 3)),
                             (env, (5,))):
            if value.shape != shape or value.dtype != np.float64 or not value.flags.c_contiguous:
                raise ValueError(f"expected a contiguous float64 buffer of shape {shape}")
        self.keepalive = (state, rows, traffic, radii, tr, boundary, hydro, env)
        self.x, self.r, self.o, self.rad, self.tr, self.bound, self.h, self.e = (
            a.ctypes.data for a in self.keepalive
        )
        self.fn = load_kernel().stf_advance
        self.rate = rate
        self.c0 = c0

    def advance(self, k: int, steps: int, issued: Array, *, t0: float = 0.) -> int:
        """Return first collision offset (1-based), zero if safe. steps=0 checks spawn."""
        if (type(k) is not int or type(steps) is not int or k < 0 or steps < 0
                or k + max(1, steps) > self.capacity or issued.dtype != np.float64
                or not issued.flags.c_contiguous or issued.shape != (self.n, 2)):
            raise ValueError("unsafe kernel bounds or invalid issued load")
        rc = self.fn(self.n, self.m, self.b, steps, t0 + k / self.rate, 1 / self.rate,
                     self.c0, self.x + 64 * self.n * k, issued.ctypes.data, self.h, self.e,
                     self.o + 16 * self.m * k, self.rad, self.tr, self.bound, self.r + 104 * k)
        if rc < 0:
            raise FloatingPointError("nonfinite RK4 stage")
        return rc


    def bypass(self, path: Array, common: Array) -> int:
        """Offline 50 Hz physical bypass of the complete layout at 200 Hz."""
        nt = len(path)
        common = np.array(common, dtype=float, copy=True, order="C")
        cmd = np.zeros((self.n, 2))
        if (self.rate != 200 or nt * 4 != self.capacity or path.dtype != np.float64
                or path.shape != (nt, self.n, 4) or not path.flags.c_contiguous
                or common.shape != (self.n,) or not np.isfinite(path).all()):
            raise ValueError("invalid bypass buffer")
        return load_kernel().stf_bypass(self.n, self.m, self.b, nt, self.x, self.h, self.e,
                                        self.o, self.rad, self.tr, self.bound, self.r, path.ctypes.data,
                                        common.ctypes.data, cmd.ctypes.data)

