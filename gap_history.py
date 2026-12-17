"""Interpolate a measured GEMM restart response after a capped GEMM prelude."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from predict import read_json
from summarize_noise import read_csv


def samples(run):
    rows = defaultdict(list)
    for row in read_csv(run / "timing.csv"):
        if row["position"]:
            key = int(row["requested_gap_us"]), int(row["position"])
            rows[key].append(row)
    return rows


def curve(run):
    result = defaultdict(dict)
    for (gap, position), rows in samples(run).items():
        clocks = [
            1000 * float(row["stamp_cycles_per_period"]) / float(row["stamp_ns_per_period"])
            for row in rows if row["stamp_cycles_per_period"]
        ]
        result[gap][position] = {
            "time_us": median(float(row["stamp_ns_per_period"]) / 1000 for row in rows),
            "clock_mhz": median(clocks) if clocks else None,
            "actual_gap_us": median(float(row["observed_gap_us"]) for row in rows),
        }
    return result


def predict_run(calibration, spec):
    measured = curve(calibration)
    gaps = sorted(measured)
    output = {}
    for gap in spec["gap_us"]:
        right = bisect_left(gaps, gap)
        if right == 0 or right == len(gaps):
            raise ValueError("Gap lies outside the measured bracket")
        lo, hi = gaps[right - 1], gaps[right]
        weight = (gap - lo) / (hi - lo)
        positions = []
        for index in range(spec["burst_groups"]):
            a, b = measured[lo][index], measured[hi][index]
            positions.append({
                key: None if a[key] is None or b[key] is None else a[key] + weight * (b[key] - a[key])
                for key in a
            })
        compute = spec["gemms_per_group"] * sum(row["time_us"] for row in positions)
        output[str(gap)] = {
            "interpolated_from_gap_us": [lo, hi], "compute_us": compute,
            "period_us": compute + positions[0]["actual_gap_us"], "groups": positions,
        }
    return {"calibration": str(calibration), "gemms_per_group": spec["gemms_per_group"],
            "predictions": output}


def score_run(prediction, validation):
    observed = curve(validation)
    results = {}
    for gap, candidate in prediction["predictions"].items():
        actual = observed[int(gap)]
        groups = candidate["groups"]
        errors = [100 * (row["time_us"] / actual[i]["time_us"] - 1) for i, row in enumerate(groups)]
        compute = prediction["gemms_per_group"] * sum(row["time_us"] for row in actual.values())
        total = compute + actual[0]["actual_gap_us"]
        results[gap] = {
            "observed_gap_us": actual[0]["actual_gap_us"],
            "observed_compute_us": compute, "observed_total_us": total,
            "first_group_error_pct": errors[0], "group_mape_pct": mean(abs(value) for value in errors),
            "max_group_error_pct": max(abs(value) for value in errors),
            "compute_error_pct": 100 * (candidate["compute_us"] / compute - 1),
            "total_error_pct": 100 * (candidate["period_us"] / total - 1),
        }
    return {"validation": str(validation), "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    data = (score_run(read_json(args.input), args.spec) if args.score
            else predict_run(args.input, read_json(args.spec)))
    print(json.dumps(data, indent=2))
