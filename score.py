"""Score predictions written before the corresponding validation phase."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from predict import read_json


def error(prediction, truth):
    return 100 * (prediction / truth - 1)


def score(prediction_path, run):
    predictions = read_json(prediction_path)
    truth = read_json(run / "truth.json")
    schedules = {}
    for name, actual in truth.items():
        baseline = predictions[name]
        comparison = {"isolated": baseline.get("isolated", baseline)["total_us"]}
        if "energy" in baseline:
            comparison["steady-energy-balance"] = baseline["energy"]["total_us"]
        short = read_json(run / f"{name}-short-prediction.json")
        comparison["short-replay"] = short["time_us"]
        if "gemm_clock_scaling" in short:
            comparison["gemm-clock-replay"] = short["gemm_clock_scaling"]["total_us"]
        timing = actual.get("instrumented", [])
        intrusive = median(row["event_us_per_period"] for row in timing) if timing else None
        schedules[name] = {
            "actual_us": actual["time_us"], "predictions_us": comparison,
            "signed_errors_pct": {key: error(value, actual["time_us"]) for key, value in comparison.items()},
            "short_replay_gpu_seconds": short["gpu_seconds"],
            "instrumented_period_difference_pct": error(intrusive, actual["time_us"]) if intrusive else None,
        }
    methods = {}
    for method in sorted({key for row in schedules.values() for key in row["signed_errors_pct"]}):
        errors = [row["signed_errors_pct"][method] for row in schedules.values() if method in row["signed_errors_pct"]]
        methods[method] = {
            "method": method, "signed_errors_pct": errors, "cases": len(errors),
            "mape_pct": mean(abs(value) for value in errors),
            "max_error_pct": max(abs(value) for value in errors),
            "within_2_pct": sum(abs(value) <= 2 for value in errors),
        }
    return {"source": str(run), "schedules": schedules, "methods": methods}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.predictions, args.validation), indent=2))
