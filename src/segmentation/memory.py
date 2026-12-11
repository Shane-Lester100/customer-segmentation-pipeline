"""Peak memory tracking with the standard library's tracemalloc."""

from __future__ import annotations

import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

MB = 1024**2


@dataclass
class MemoryUsage:
    peak_mb: float | None = None
    current_mb: float | None = None


@contextmanager
def track_memory(enabled: bool = True) -> Iterator[MemoryUsage]:
    """Record the peak Python-allocated memory inside the block.

    numpy and pandas report their buffers to tracemalloc, so this covers the data
    frames and arrays that dominate this pipeline.
    """
    usage = MemoryUsage()
    if not enabled:
        yield usage
        return
    owns_tracer = not tracemalloc.is_tracing()
    if owns_tracer:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    try:
        yield usage
    finally:
        current, peak = tracemalloc.get_traced_memory()
        usage.current_mb, usage.peak_mb = current / MB, peak / MB
        if owns_tracer:
            tracemalloc.stop()
