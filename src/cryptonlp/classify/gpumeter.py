"""GPU power and memory while a bake-off scorer works (article Section 4.7, "eficiência").

Standard library only, on purpose: the same file runs inside the ``hf-scorer`` container, where it
is mounted at ``/app/scripts/gpumeter.py`` (Compose), and next to the vLLM and Ollama servers on
the host. It reads ``nvidia-smi`` once every ``interval_ms`` while a ``with`` block runs.

What it measures is the **whole card**, not one process: whatever else holds memory or draws power
(a display, a server that is up but idle) is in the numbers. So it reports two energies:

- ``energy_wh_gross``: the card's power integrated over the scoring window;
- ``energy_wh_net``: the same minus the idle power, taken as the median of the ``idle_seconds``
  before the window opens (the model already loaded, nothing running), times the window.

``peak_memory_mib`` is the highest ``memory.used`` in the window and ``idle_memory_mib`` the
median before it, so the difference is what the scoring added. Without ``nvidia-smi`` (or a GPU)
the meter does nothing and ``summary`` returns ``None``.
"""

from __future__ import annotations

import itertools
import statistics
import subprocess
import threading
import time
from collections.abc import Sequence
from types import TracebackType
from typing import Any

QUERY = ["nvidia-smi", "--query-gpu=power.draw,memory.used", "--format=csv,noheader,nounits"]


class GpuMeter:
    def __init__(
        self,
        *,
        interval_ms: int = 500,
        idle_seconds: float = 3.0,
        command: Sequence[str] | None = None,
    ) -> None:
        self.interval_ms = interval_ms
        self.idle_seconds = idle_seconds
        self.command = list(command) if command else [*QUERY, f"-lms={interval_ms}"]
        self._samples: list[tuple[float, float, float]] = []  # monotonic time, watts, MiB
        self._proc: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._opened = 0.0
        self._closed = 0.0
        self.available = False

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            try:
                watts, mib = (float(x) for x in line.strip().split(","))
            except ValueError:
                continue  # "[N/A]" or a blank line
            self._samples.append((time.monotonic(), watts, mib))

    def __enter__(self) -> GpuMeter:
        try:
            self._proc = subprocess.Popen(
                self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
            )
        except (FileNotFoundError, PermissionError):
            return self
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        time.sleep(self.idle_seconds)  # idle baseline: the model is loaded, nothing runs yet
        self._opened = time.monotonic()
        self.available = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._closed = time.monotonic()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._reader is not None:
            self._reader.join(timeout=5)

    def summary(self, posts: int) -> dict[str, Any] | None:
        """The window's numbers, or ``None`` when the card could not be read."""
        if not self.available:
            return None
        idle = [s for s in self._samples if s[0] <= self._opened]
        window = [s for s in self._samples if self._opened < s[0] <= self._closed]
        if not idle or len(window) < 2:
            return None
        seconds = self._closed - self._opened
        idle_w = statistics.median(s[1] for s in idle)
        # Trapezoid over the samples, with the window's ends held at the nearest reading.
        points = [(self._opened, window[0][1]), *[(s[0], s[1]) for s in window]]
        points.append((self._closed, window[-1][1]))
        joules = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in itertools.pairwise(points))
        gross = joules / 3600
        net = max(gross - idle_w * seconds / 3600, 0.0)
        per_1000 = 1000 / posts if posts else 0.0
        return {
            "window_seconds": seconds,
            "samples": len(window),
            "interval_ms": self.interval_ms,
            "idle_power_w": idle_w,
            "mean_power_w": joules / seconds if seconds else 0.0,
            "peak_power_w": max(s[1] for s in window),
            "energy_wh_gross": gross,
            "energy_wh_net": net,
            "energy_wh_gross_per_1000_posts": gross * per_1000,
            "energy_wh_net_per_1000_posts": net * per_1000,
            "idle_memory_mib": statistics.median(s[2] for s in idle),
            "peak_memory_mib": max(s[2] for s in window),
        }
