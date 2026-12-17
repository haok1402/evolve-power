"""Predict serial activity durations with a GEMM clock and measured clock ratios."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from energy import energy_prediction
from predict import read_json


COMPUTE_SCALED = {"gemm", "attention"}


def calibrate(cases):
    pairs = [data for name, data in cases.items() if name.endswith("_mix")]
    profiles = {}
    for name, case in cases.items():
        if len(case["operations"]) != 1:
            continue
        sample = case["operations"][0]
        clock_ratio = []
        for pair in pairs:
            gemm_clocks = [activity["clock_mhz"] for activity in pair["operations"]
                           if activity["op"] == "gemm" and activity["clock_mhz"]]
            op_clocks = [activity["clock_mhz"] for activity in pair["operations"]
                         if activity["op"] == name and activity["clock_mhz"]]
            if gemm_clocks and op_clocks:
                clock_ratio.append(median(op_clocks) / median(gemm_clocks))
        profiles[name] = {
            "name": name, "activity_us": sample["time_us"], "isolated_clock_mhz": sample["clock_mhz"],
            "activity_cycles": sample["clock_cycles"],
            "per_call_non_activity_us": max(0, case["without_tracing_us"] - sample["time_us"]),
            "active_clock_ratio_to_gemm": median(clock_ratio) if clock_ratio else None,
        }
    return profiles


def prediction(schedules, activity_profiles, power_profiles, duty):
    output = {}
    for name, schedule in schedules.items():
        gemm_clock = energy_prediction(schedule, power_profiles, duty)["gemm_effective_clock_mhz"]
        rows = []
        for op in schedule["streams"][0]:
            profile = activity_profiles[op]
            if op in COMPUTE_SCALED:
                clock = gemm_clock * profile["active_clock_ratio_to_gemm"]
                estimate_us = profile["activity_cycles"] / clock
            else:
                clock = None
                estimate_us = profile["activity_us"]
            rows.append({
                "op": op, "active_clock_mhz": clock, "activity_us": estimate_us,
                "isolated_activity_us": profile["activity_us"],
                "cycles": profile["activity_cycles"] if op in COMPUTE_SCALED else None,
                "non_activity_us": profile["per_call_non_activity_us"],
            })
        output[name] = {
            "gemm_clock_from_energy_mhz": gemm_clock, "operations": rows,
            "total_us": sum(row["activity_us"] + row["non_activity_us"] for row in rows),
            "isolated_total_us": sum(row["isolated_activity_us"] + row["non_activity_us"] for row in rows),
        }
    return output


def signed_error(predicted, actual):
    return 100 * (predicted / actual - 1)


def evaluate(predictions, actual):
    cases = {}
    error_set = {"isolated": [], "energy-clock-ratio": [], "observed-clock-diagnostic": []}
    for name, predicted in predictions.items():
        measured = actual[name]
        rows = []
        for pred, truth in zip(predicted["operations"], measured["operations"], strict=True):
            if pred["op"] != truth["op"]:
                raise ValueError(f"Activity alignment differs for {name}")
            errors = {
                "isolated": signed_error(pred["isolated_activity_us"], truth["time_us"]),
                "energy-clock-ratio": signed_error(pred["activity_us"], truth["time_us"]),
            }
            if pred["cycles"] and truth["clock_mhz"]:
                errors["observed-clock-diagnostic"] = signed_error(
                    pred["cycles"] / truth["clock_mhz"], truth["time_us"],
                )
            for key, error in errors.items():
                error_set[key].append(error)
            rows.append({
                "op": truth["op"], "actual_activity_us": truth["time_us"],
                "predicted_activity_us": pred["activity_us"],
                "actual_clock_mhz": truth["clock_mhz"], "predicted_clock_mhz": pred["active_clock_mhz"],
                "signed_errors_pct": errors,
            })
        cases[name] = {
            "unprofiled_time_us": measured["without_tracing_us"],
            "trace_shift_pct": measured["capture_time_shift_pct"],
            "isolated_total_error_pct": signed_error(predicted["isolated_total_us"], measured["without_tracing_us"]),
            "energy_clock_total_error_pct": signed_error(predicted["total_us"], measured["without_tracing_us"]),
            "operations": rows,
        }
    metrics = {
        key: {
            "activity_count": len(values), "within_2_pct": sum(abs(err) <= 2 for err in values),
            "activity_mape_pct": mean(map(abs, values)), "activity_max_abs_error_pct": max(map(abs, values)),
        }
        for key, values in error_set.items() if values
    }
    return {"cases": cases, "activity_metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_subparsers(dest="command", required=True)
    profile = task.add_parser("profile")
    profile.add_argument("trace_summary", type=Path)
    model = task.add_parser("predict")
    model.add_argument("schedules", type=Path)
    model.add_argument("activity_profiles", type=Path)
    model.add_argument("power_profiles", type=Path)
    model.add_argument("duty", type=Path)
    score = task.add_parser("score")
    score.add_argument("predictions", type=Path)
    score.add_argument("validation", type=Path)
    args = parser.parse_args()
    if args.command == "profile":
        result = calibrate(read_json(args.trace_summary)["cases"])
    elif args.command == "predict":
        result = prediction(read_json(args.schedules)["held_out"], read_json(args.activity_profiles),
                            read_json(args.power_profiles)["kernels"], read_json(args.duty))
    else:
        result = evaluate(read_json(args.predictions), read_json(args.validation)["cases"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
