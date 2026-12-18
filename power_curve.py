"""Predict and score wall-time board power curves at a specified bin width."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from predict import read_json
from telemetry import energy_slope


def predict_curve(operations, profiles):
    segments = []
    end_s = 0.0
    for entry in operations:
        op, calls = entry["op"], entry["calls"]
        profile = profiles[op]
        if calls <= 0:
            raise ValueError("Each power curve segment needs a positive operation count")
        duration_s = 1e-6 * calls * profile["elapsed_wall_us_per_period"] / profile["calls_per_period"]
        segments.append({"op": op, "calls": calls, "start_s": end_s,
                         "end_s": end_s + duration_s, "power_w": profile["board_w"]})
        end_s += duration_s
    return segments


def buffer_pattern_envelope(operations, profiles):
    curves = {pattern: predict_curve(operations, calibration) for pattern, calibration in profiles.items()}
    ranges = []
    for matched in zip(*curves.values(), strict=True):
        watts = [step["power_w"] for step in matched]
        durations = [step["end_s"] - step["start_s"] for step in matched]
        ranges.append({"op": matched[0]["op"], "calls": matched[0]["calls"],
                       "power_range_w": [min(watts), max(watts)],
                       "duration_range_s": [min(durations), max(durations)]})
    return {"candidate_curves": curves, "per_phase_ranges": ranges,
            "range_scope": "Envelope of the calibrated buffer patterns"}


def bin_average(segments, start, end):
    integral = sum(segment["power_w"] * max(0, min(end, segment["end_s"]) - max(start, segment["start_s"]))
                   for segment in segments)
    return integral / (end - start)


def compare(frozen, observed, sensors, width):
    result, errors = {}, {}
    powers = {}
    for case in observed:
        trial, pattern, phases = case["trial"], case["pattern"], case["segments"]
        first, last = phases[0]["host_start_ns"], phases[-1]["host_end_ns"]
        actual_seconds = (last - first) / 1e9
        predictions = {"ops_only": frozen["ops_only"], "buffer_pattern_known": frozen[pattern]}
        bins = []
        common = min(actual_seconds, *(curve[-1]["end_s"] for curve in predictions.values()))
        for index in range(int(common / width)):
            start, end = index * width, (index + 1) * width
            relevant = [row for row in sensors if first + start * 1e9 <= row["host_ns"] < first + end * 1e9]
            actual = energy_slope(relevant)
            predicted = {method: bin_average(curve, start, end) for method, curve in predictions.items()}
            signed = {method: 100 * (estimate / actual - 1) for method, estimate in predicted.items()}
            for method, value in signed.items():
                errors.setdefault(pattern, {}).setdefault(method, []).append(value)
            bins.append({"start_s": start, "end_s": end, "actual_w": actual,
                         "predicted_w": predicted, "signed_errors_pct": signed})
        result[str(trial)] = {"pattern": pattern, "actual_duration_s": actual_seconds,
                              "predicted_duration_s": {key: curve[-1]["end_s"] for key, curve in predictions.items()},
                              "bins": bins}
        for phase in phases:
            powers.setdefault(phase["op"], {}).setdefault(pattern, []).append(phase["board_w"])

    phase_comparisons = {}
    for op, observations in powers.items():
        levels = {pattern: median(values) for pattern, values in observations.items()}
        low, high = sorted(levels, key=levels.get)
        contrast = levels[high] - levels[low]
        nearest_low, nearest_high = max(observations[low]), min(observations[high])
        nearest_gap = max(0, nearest_high - nearest_low)
        phase_comparisons[op] = {
            "measured_board_w": levels,
            "measurement_ranges_w": {pattern: [min(values), max(values)]
                                     for pattern, values in observations.items()},
            "contrast_w": contrast,
            "minimax_relative_error_pct": 100 * contrast / sum(levels.values()),
            "minimax_from_closest_repeats_pct": 100 * nearest_gap / (nearest_low + nearest_high),
        }
    stats = {
        pattern: {method: {
            "mape_pct": mean(map(abs, values)), "worst_abs_pct": max(map(abs, values)),
            "within_2_pct": sum(abs(error) <= 2 for error in values), "bins": len(values),
        } for method, values in models.items()}
        for pattern, models in errors.items()
    }
    return {"curve_bin_seconds": width, "trials": result, "metrics": stats,
            "phase_comparisons": phase_comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    benchmark = commands.add_parser("score")
    benchmark.add_argument("run", type=Path)
    forecast = commands.add_parser("predict")
    forecast.add_argument("profiles", type=Path)
    forecast.add_argument("operations", type=Path)
    forecast.add_argument("--buffer-pattern", choices=["unknown", "reuse", "rotate"], default="unknown")
    args = parser.parse_args()
    if args.mode == "predict":
        operations, profiles = read_json(args.operations), read_json(args.profiles)
        if args.buffer_pattern == "unknown":
            result = buffer_pattern_envelope(operations, profiles)
        else:
            result = predict_curve(operations, profiles[args.buffer_pattern])
    else:
        with (args.run / "telemetry.csv").open() as file:
            sensors = [{"host_ns": int(row["host_ns"]), "energy_j": float(row["energy_j"]) if row["energy_j"] else None}
                       for row in csv.DictReader(file)]
        frozen = read_json(args.run / "predictions.json")
        observed = read_json(args.run / "observed.json")
        width = read_json(args.run / "metadata.json")["spec"]["curve_bin_seconds"]
        result = compare(frozen, observed, sensors, width)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
