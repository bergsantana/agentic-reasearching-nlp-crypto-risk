"""The GPU meter, against a stand-in for nvidia-smi (no card needed)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from cryptonlp.classify.gpumeter import GpuMeter

# 20 readings a second for as long as the meter runs: 50 W and 1,000 MiB while idle, then 150 W
# and 3,000 MiB once a file appears (the "work").
FAKE = """
import sys, time, pathlib
flag = pathlib.Path(sys.argv[1])
while True:
    busy = flag.exists()
    print("%s, %s" % (150.0 if busy else 50.0, 3000 if busy else 1000), flush=True)
    time.sleep(0.05)
"""


def meter(tmp_path: Path, **kw: float) -> tuple[GpuMeter, Path]:
    script, flag = tmp_path / "fake_smi.py", tmp_path / "busy"
    script.write_text(FAKE)
    return GpuMeter(command=[sys.executable, str(script), str(flag)], **kw), flag  # type: ignore[arg-type]


def test_energy_net_of_idle_and_peak_memory(tmp_path: Path) -> None:
    m, flag = meter(tmp_path, idle_seconds=0.4)
    with m:
        flag.write_text("x")  # the work begins: the card jumps to 150 W
        time.sleep(1.0)
    s = m.summary(posts=500)
    assert s is not None
    assert s["idle_power_w"] == 50.0 and s["idle_memory_mib"] == 1000
    assert s["peak_power_w"] == 150.0 and s["peak_memory_mib"] == 3000
    # About a second at 150 W is about 0.042 Wh gross; net of 50 W idle it is about 0.028 Wh.
    assert 0.035 < s["energy_wh_gross"] < 0.045
    assert 0.022 < s["energy_wh_net"] < 0.032
    assert s["energy_wh_net_per_1000_posts"] == pytest.approx(s["energy_wh_net"] * 2)


def test_a_missing_nvidia_smi_does_nothing(tmp_path: Path) -> None:
    m = GpuMeter(command=[str(tmp_path / "no-such-binary")], idle_seconds=0.1)
    with m:
        pass
    assert m.available is False and m.summary(posts=10) is None


def test_hf_scorer_script_sees_the_same_meter() -> None:
    link = Path(__file__).resolve().parents[1] / "scripts" / "gpumeter.py"
    real = Path(__file__).resolve().parents[1] / "src/cryptonlp/classify/gpumeter.py"
    assert link.resolve() == real.resolve()
