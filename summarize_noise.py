"""Summarize runs as contiguous two-second blocks, retaining raw samples."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def mid(rows, key):
    values = [float(row[key]) for row in rows if row[key]]
    return median(values) if values else None


def span(values):
    values = [value for value in values if value is not None]
    if len(values) < 2:
        return None
    return 100 * (max(values) - min(values)) / median(values)


def summarize(path):
    metadata = json.loads((path / "metadata.json").read_text())
    rows = read_csv(path / "timing.csv")
    telemetry = read_csv(path / "telemetry.csv")
    epoch = int(rows[0]["host_start_ns"])
    end = max(float(row["elapsed_s"]) for row in rows)
    blocks = []
    for start in range(0, int(end) - 1, 2):
        timing = [row for row in rows if start <= float(row["elapsed_s"]) < start + 2]
        sensor = [
            row for row in telemetry if start <= (int(row["host_ns"]) - epoch) * 1e-9 < start + 2
        ]
        if not timing:
            continue
        effective_clock = [
            1000 * float(row["stamp_cycles_per_gemm"]) / float(row["stamp_ns_per_gemm"])
            for row in timing if row["stamp_cycles_per_gemm"]
        ]
        blocks.append({
            "start_s": start, "batches": len(timing), "matched_sms": len(effective_clock),
            "event_us": mid(timing, "event_us_per_gemm"),
            "stamp_mhz": median(effective_clock) if effective_clock else None,
            "stamp_cycles": mid(timing, "stamp_cycles_per_gemm"),
            "nvml_sm_mhz": mid(sensor, "sm_mhz"),
            "power_w": mid(sensor, "power_w"),
            "temperature_c": mid(sensor, "gpu_c"),
        })
    # Exclude the first four seconds when comparing late blocks across GPUs.
    settled = [block["event_us"] for block in blocks if block["start_s"] >= 4]
    if not settled:
        raise ValueError(f"{path}: fewer than six seconds of completed blocks")
    return {
        "run": str(path), **metadata, "settled_event_us": median(settled),
        "within_gpu_block_span_pct": span(settled), "blocks": blocks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--ignore-incomplete", action="store_true")
    args = parser.parse_args()
    incomplete = [
        path for path in args.runs
        if not all((path / name).is_file() for name in ("metadata.json", "timing.csv", "telemetry.csv"))
    ]
    if incomplete and not args.ignore_incomplete:
        parser.error(f"Incomplete run directories: {', '.join(map(str, incomplete))}")
    runs = [summarize(path) for path in args.runs if path not in incomplete]
    if not runs:
        parser.error("No complete measurements")
    print(json.dumps({
        "runs": runs, "excluded_incomplete_runs": [str(path) for path in incomplete],
        "between_run_median_span_pct": span([run["settled_event_us"] for run in runs]),
    }, indent=2))


if __name__ == "__main__":
    main()
