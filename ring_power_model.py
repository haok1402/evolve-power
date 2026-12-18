"""Forecast steady power, energy and time for measured two-rank ring layouts."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from power_budget import compose, relative_error
from predict import observed_interval, read_json


METRICS = ("time_us", "pair_energy_mj", "mean_board_w_per_gpu")


def interpolate(n0, n1, value0, value1, n):
    return value0 + (value1 - value0) * (n - n0) / (n1 - n0)


def work_interpolate(n0, n1, value0, value1, n):
    # With fixed head size, tensor work is quadratic and bytes moved are linear.
    return n * interpolate(n0, n1, value0 / n0, value1 / n1, n)


def aggregate(rows, idle_w, *, predicted=False):
    if predicted:
        time_us = max(row["cap_model_time_us"] for row in rows)
        energy_uj = sum(row["incremental_energy_uj"] for row in rows) + sum(idle_w) * time_us
    else:
        time_us = max(row["time_us"] for row in rows)
        energy_uj = sum(row["active_board_energy_uj"] + watts * (time_us - row["time_us"])
                        for row, watts in zip(rows, idle_w, strict=True))
    return {
        "time_us": time_us, "pair_energy_mj": energy_uj / 1000,
        "mean_board_w_per_gpu": energy_uj / time_us / len(rows),
    }


def anchors(path):
    score = read_json(path / "score.json")
    rank_dirs = [path / f"rank-{rank}" for rank in range(2)]
    idle = [read_json(root / "idle.json") for root in rank_dirs]
    profiles = [read_json(root / "profiles.json") for root in rank_dirs]
    fixture = read_json(rank_dirs[0] / "metadata.json")["config"]
    return score, idle, profiles, fixture


def forecast(path, low, high, tokens, layout):
    if not low <= tokens <= high or low >= high:
        raise ValueError("Token count lies outside the measured bracket")
    score, idle, profiles, fixture = anchors(path)
    lower, upper = score["cases"][str(low)][layout], score["cases"][str(high)][layout]
    watts = [row["power_w"] for row in idle]
    time_us = work_interpolate(low, high, lower["time_us"], upper["time_us"], tokens)
    incremental_mj = work_interpolate(low, high, lower["pair_incremental_energy_mj"],
                                     upper["pair_incremental_energy_mj"], tokens)
    pair_energy = incremental_mj + sum(watts) * time_us / 1000
    # Rank measurements at the anchors already include interactions in this layout.
    conditioned = {
        "time_us": time_us, "pair_energy_mj": pair_energy,
        "mean_board_w_per_gpu": 1000 * pair_energy / time_us / len(watts),
    }
    proposals = []
    for rank, profile in enumerate(profiles):
        lower_ops, upper_ops = profile[str(low)], profile[str(high)]
        estimates = {}
        for op, low_profile in lower_ops.items():
            interp = work_interpolate if op in {"local", "remote"} else interpolate
            estimates[op] = {key: interp(low, high, low_profile[key], upper_ops[op][key], tokens)
                             for key in ("time_us", "incremental_energy_uj")}
        proposals.append(compose(fixture["held_out"][layout], estimates, idle[rank]))
    return {
        "isolated_composition": aggregate(proposals, watts, predicted=True),
        "conditioned_energy_time": conditioned,
        "interpolated_watts": {"mean_board_w_per_gpu": interpolate(
            low, high, lower["mean_board_w_per_gpu"], upper["mean_board_w_per_gpu"], tokens,
        )},
        "always_cap": {"mean_board_w_per_gpu": mean(record["cap_w"] for record in idle)},
    }


def headroom_prediction(low, high, lower, upper, tokens, cap):
    low_gap = cap - lower["mean_board_w_per_gpu"]
    high_gap = cap - upper["mean_board_w_per_gpu"]
    if min(low_gap, high_gap) <= 0:
        raise ValueError("Headroom interpolation requires anchors below the board cap")
    gap = math.exp(interpolate(low, high, math.log(low_gap), math.log(high_gap), tokens))
    power = cap - gap
    time_us = work_interpolate(low, high, lower["time_us"], upper["time_us"], tokens)
    return {"mean_board_w_per_gpu": power, "time_us": time_us, "pair_energy_mj": 2 * power * time_us / 1000}


def measured_midpoint(path, tokens, layout):
    roots = [path / f"rank-{rank}" for rank in range(2)]
    idle = [read_json(root / "idle.json")["power_w"] for root in roots]
    short_phases = [read_json(root / "short-predictions.json")[str(tokens)][layout] for root in roots]
    return aggregate(short_phases, idle)


def forecast_with_headroom(path, low, high, tokens, layout, midpoint_run, midpoint_tokens):
    if not low < midpoint_tokens < high:
        raise ValueError("Midpoint must be inside the original calibration interval")
    estimates = forecast(path, low, high, tokens, layout)
    score = read_json(path / "score.json")
    lower, upper = score["cases"][str(low)][layout], score["cases"][str(high)][layout]
    cap = estimates["always_cap"]["mean_board_w_per_gpu"]
    estimates["two_anchor_headroom"] = headroom_prediction(low, high, lower, upper, tokens, cap)
    middle = measured_midpoint(midpoint_run, midpoint_tokens, layout)
    if tokens <= midpoint_tokens:
        bracket = (low, midpoint_tokens, lower, middle)
    else:
        bracket = (midpoint_tokens, high, middle, upper)
    estimates["piecewise_headroom"] = headroom_prediction(*bracket, tokens, cap)
    return estimates


def predict_suite(spec):
    calibration = Path(spec["anchor_run"])
    low, high = spec["anchors"]
    midpoint = spec.get("midpoint_run")
    result = {}
    for tokens in spec["held_out_tokens"]:
        estimates = {}
        for layout in spec["layouts"]:
            if midpoint:
                estimates[layout] = forecast_with_headroom(calibration, low, high, tokens, layout,
                                                           Path(midpoint), spec["midpoint_tokens"])
            else:
                estimates[layout] = forecast(calibration, low, high, tokens, layout)
        result[str(tokens)] = estimates
    return result


def score_run(run):
    roots = [run / f"rank-{rank}" for rank in range(2)]
    frozen = read_json(run / "frozen-predictions.json")
    validation = [read_json(root / "validation.json") for root in roots]
    shorts = [read_json(root / "short-predictions.json") for root in roots]
    idle_w = [read_json(root / "idle.json")["power_w"] for root in roots]
    cases, errors = {}, {}
    for n, layouts in frozen.items():
        cases[n] = {}
        for layout, proposals in layouts.items():
            actual = aggregate([rank[n][layout] for rank in validation], idle_w)
            short_rows = [rank[n][layout] for rank in shorts]
            estimates = {**proposals, "short_replay": aggregate(short_rows, idle_w)}
            signed = {}
            for method, prediction in estimates.items():
                signed[method] = {key: relative_error(prediction[key], actual[key])
                                  for key in METRICS if key in prediction}
                for key, value in signed[method].items():
                    errors.setdefault(method, {}).setdefault(key, []).append(value)
            cases[n][layout] = {
                "actual": actual, "predictions": estimates, "errors_pct": signed,
                "replay_gpu_seconds": sum(row["phase_seconds"] for row in short_rows),
            }
    metrics = {
        method: {
            key: {"mape_pct": mean(map(abs, values)), "worst_abs_pct": max(map(abs, values)),
                  "within_2_pct": sum(abs(value) <= 2 for value in values), "cases": len(values)}
            for key, values in fields.items()
        }
        for method, fields in errors.items()
    }
    return {"cases": cases, "metrics": metrics}


def add_validation_ranges(estimates, report, layout):
    same_layout = [schedules[layout] for schedules in report["cases"].values() if layout in schedules]
    for method, prediction in estimates.items():
        residual_rows = [row["errors_pct"][method] for row in same_layout if method in row["errors_pct"]]
        ranges = {}
        for key in METRICS:
            residuals = [row[key] for row in residual_rows if key in row]
            if residuals:
                ranges[key] = observed_interval(prediction[key], residuals)
        prediction["observed_ranges"] = ranges
        prediction["range_validation_count"] = len(residual_rows)
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    suite = commands.add_parser("suite")
    suite.add_argument("spec", type=Path)
    one = commands.add_parser("predict")
    one.add_argument("anchor_run", type=Path)
    one.add_argument("tokens", type=int)
    one.add_argument("layout")
    one.add_argument("--anchors", nargs=2, type=int, default=[2048, 8192])
    one.add_argument("--validation", type=Path, help="Historical residual ranges for the same layout")
    one.add_argument("--midpoint-run", type=Path)
    one.add_argument("--midpoint-tokens", type=int, default=4096)
    score = commands.add_parser("score")
    score.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.mode == "suite":
        result = predict_suite(read_json(args.spec))
    elif args.mode == "predict":
        if args.midpoint_run:
            result = forecast_with_headroom(args.anchor_run, *args.anchors, args.tokens, args.layout,
                                            args.midpoint_run, args.midpoint_tokens)
        else:
            result = forecast(args.anchor_run, *args.anchors, args.tokens, args.layout)
        if args.validation:
            result = add_validation_ranges(result, read_json(args.validation), args.layout)
    else:
        result = score_run(args.run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
