"""Minimal hardware facts used to pick and guard model settings (no extra deps)."""

from __future__ import annotations

import os
from functools import lru_cache


def meminfo_mb() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts and parts[0].isdigit():
                    out[key] = int(parts[0]) // 1024
    except OSError:
        pass
    return out


def available_memory_mb() -> int:
    return meminfo_mb().get("MemAvailable", 0)


def swap_free_mb() -> int:
    return meminfo_mb().get("SwapFree", 0)


@lru_cache(maxsize=1)
def physical_cores() -> int:
    cores: set[tuple[str, str]] = set()
    phys = core = None
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":")[1].strip()
                    cores.add((phys or "0", core))
    except OSError:
        pass
    return len(cores) or max(1, (os.cpu_count() or 2) // 2)


def cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # no CUDA runtime / driver: CPU only
        return 0
