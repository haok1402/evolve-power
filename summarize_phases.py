"""Summarize event time, board power, and effective clock in each measured phase."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from summarize_noise import mid, read_csv


def phases(run, timing_name="timing.csv", telemetry_name="telemetry.csv"):
    rows = read_csv(run / timing_name)
    telemetry = read_csv(run / telemetry_name)
    groups = defaultdict(list)
    for row in rows:
        groups[row["phase"]].append(row)
    result = {}
    for phase, whole in groups.items():
        late = whole[len(whole) // 2 :]
        start = int(late[0]["host_start_ns"])
        finish = int(late[-1]["host_end_ns"])
        sensors = [row for row in telemetry if start <= int(row["host_ns"]) <= finish]
        rates = [1000 * float(row["stamp_cycles_per_period"]) / float(row["stamp_ns_per_period"])
                 for row in late if row["stamp_cycles_per_period"] and row["stamp_ns_per_period"]]
        result[phase] = {
            "time_us": mid(late, "event_us_per_period"), "power_w": mid(sensors, "power_w"),
            "temperature_c": mid(sensors, "gpu_c"), "effective_clock_mhz": median(rates) if rates else None,
            "cycles": mid(late, "stamp_cycles_per_period"),
            "gpu_seconds": (finish - int(whole[0]["host_start_ns"])) * 1e-9,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--timing", default="timing.csv")
    parser.add_argument("--telemetry", default="telemetry.csv")
    args = parser.parse_args()
    print(json.dumps(phases(args.run, args.timing, args.telemetry), indent=2))
