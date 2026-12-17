"""Convert isolated calibration samples into measured kernel profiles."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from summarize_noise import mid, read_csv, span


def summarize(path):
    timing = read_csv(path / "timing.csv")
    telemetry = read_csv(path / "telemetry.csv")
    groups = defaultdict(list)
    for row in timing:
        groups[row["phase"]].append(row)

    phases = defaultdict(list)
    for phase, rows in groups.items():
        start = int(rows[0]["host_start_ns"])
        finish = int(rows[-1]["host_end_ns"])
        late_start = (start + finish) // 2
        late = [row for row in rows if int(row["host_start_ns"]) >= late_start]
        sensors = [row for row in telemetry if late_start <= int(row["host_ns"]) <= finish]
        speed = [
            1000 * float(row["stamp_cycles_per_period"]) / float(row["stamp_ns_per_period"])
            for row in late if row["stamp_cycles_per_period"]
        ]
        seconds = (finish - start) * 1e-9
        energy_samples = [row for row in sensors if row["energy_j"]]
        energy_w = None
        if len(energy_samples) > 1:
            first, last = energy_samples[0], energy_samples[-1]
            dt = (int(last["host_ns"]) - int(first["host_ns"])) * 1e-9
            if dt > 0:
                energy_w = (float(last["energy_j"]) - float(first["energy_j"])) / dt
        phases[phase.split("-", 1)[1]].append({
            "phase": phase, "seconds": seconds,
            "time_us": mid(late, "event_us_per_period"),
            "effective_clock_mhz": median(speed) if speed else None,
            "valid_clock_windows": len(speed), "total_windows": len(late),
            "window_cycles": mid(late, "stamp_cycles_per_period"),
            "nvml_clock_mhz": mid(sensors, "sm_mhz"),
            "cap_w": mid(sensors, "cap_w"), "power_w": mid(sensors, "power_w"),
            "energy_slope_w": energy_w, "temperature_c": mid(sensors, "gpu_c"),
        })
    kernels = {}
    for name, measurements in phases.items():
        clocks = [row["effective_clock_mhz"] for row in measurements if row["effective_clock_mhz"]]
        times = [row["time_us"] for row in measurements]
        kernels[name] = {
            "time_us": median(times),
            "effective_clock_mhz": median(clocks) if clocks and name in {"gemm", "attention"} else None,
            "within_device_phase_span_pct": span(times),
            "profile_gpu_seconds": sum(row["seconds"] for row in measurements),
            "measurements": measurements,
        }
    return {"source": str(path), "metadata": json.loads((path / "metadata.json").read_text()),
            "kernels": kernels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run), indent=2))
