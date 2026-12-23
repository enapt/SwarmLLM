"""The clock a speed is timed on.

Linux's CLOCK_MONOTONIC (Python's `perf_counter` and `monotonic`, Rust's `Instant`) is
sped up and slowed down to follow a time server (clock_gettime(2)). On a WSL laptop with
two time services that disagreed it ran 6-10% slow for days (2026-12-24), so every speed
timed on it read that much too high. CLOCK_MONOTONIC_RAW is steered by nothing.
"""

import time

_RAW = getattr(time, "CLOCK_MONOTONIC_RAW", None)


def seconds():
    return time.perf_counter() if _RAW is None else time.clock_gettime(_RAW)
