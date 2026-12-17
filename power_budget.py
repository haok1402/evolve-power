"""Compose measured operation energy budgets for new schedules."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from predict import predict, read_json


ATTENTION = ("norm1", "qkv", "sdpa", "out", "resid1")
MLP = ("norm2", "up", "gelu", "down", "resid2")
FORWARD = ATTENTION + MLP


def transformer_schedule(layout):
    layouts = {
        "single": [FORWARD],
        "attention": [ATTENTION],
        "serial": [FORWARD * 2],
        "interleaved": [ATTENTION * 2 + MLP * 2],
        "stack": [FORWARD * 2],
        "overlap": [FORWARD, FORWARD],
    }
    return {"streams": [list(stream) for stream in layouts[layout]]}


def compose(schedule, profiles, idle):
    timings = {
        name: {"time_us": profile["time_us"],
               "effective_clock_mhz": profile.get("effective_window_clock_mhz")}
        for name, profile in profiles.items()
    }
    timeline = predict(schedule, timings)
    time_us = timeline["total_us"]
    if time_us <= 0:
        raise ValueError("Power composition requires a nonempty period")
    incremental = sum(profiles[step["op"]]["incremental_energy_uj"]
                      for step in timeline["operations"] if step["op"] != "idle")
    idle_w, cap_w = idle["power_w"], idle["cap_w"]
    if idle_w >= cap_w:
        raise ValueError("Measured idle power must be lower than the enforced cap")
    capped_time_us = max(time_us, incremental / (cap_w - idle_w))
    return {
        "time_us": time_us, "active_board_w": idle_w + incremental / time_us,
        "incremental_energy_uj": incremental, "active_board_energy_uj": incremental + idle_w * time_us,
        "cap_model_time_us": capped_time_us, "cap_model_board_w": idle_w + incremental / capped_time_us,
        "cap_model_board_energy_uj": incremental + idle_w * capped_time_us,
    }


def relative_error(predicted, actual):
    return 100 * (predicted / actual - 1)


def score(run):
    observed = read_json(run / "validation.json")
    predicted = read_json(run / "predictions.json")
    idle = read_json(run / "idle.json")
    controls = read_json(run / "controls.json")
    fields = ("time_us", "board_w", "active_board_w", "active_board_energy_uj",
              "incremental_energy_uj", "temperature_c", "effective_window_clock_mhz", "device_duty")
    cases = {}
    for name, repeats in observed.items():
        truth = {}
        for key in fields:
            values = [item[key] for item in repeats if item[key] is not None]
            truth[key] = median(values) if values else None
        estimate = predicted[name]
        diagnostic = idle["power_w"] + estimate["incremental_energy_uj"] / truth["time_us"]
        cases[name] = {
            **truth, "repeats": len(repeats),
            "observed_power_range_w": [min(x["active_board_w"] for x in repeats),
                                       max(x["active_board_w"] for x in repeats)],
            "prediction": estimate, "power_with_actual_time_w": diagnostic,
            "errors_pct": {
                "uncapped_power": relative_error(estimate["active_board_w"], truth["active_board_w"]),
                "capped_power": relative_error(estimate["cap_model_board_w"], truth["active_board_w"]),
                "always_report_cap": relative_error(idle["cap_w"], truth["active_board_w"]),
                "power_with_actual_time": relative_error(diagnostic, truth["active_board_w"]),
                "incremental_energy": relative_error(estimate["incremental_energy_uj"], truth["incremental_energy_uj"]),
                "capped_time": relative_error(estimate["cap_model_time_us"], truth["time_us"]),
                "capped_energy": relative_error(estimate["cap_model_board_energy_uj"], truth["active_board_energy_uj"]),
            },
        }
    methods = {}
    if cases:
        for field in next(iter(cases.values()))["errors_pct"]:
            errors = [abs(result["errors_pct"][field]) for result in cases.values()]
            methods[field] = {"mape_pct": mean(errors), "max_abs_error_pct": max(errors),
                              "within_2_pct": sum(value <= 2 for value in errors)}
    return {"cases": cases, "metrics": methods, "controls": controls,
            "idle_power_w": idle["power_w"], "cap_w": idle["cap_w"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    model = sub.add_parser("predict", help="Predict a new JSON schedule with measured operation profiles")
    model.add_argument("run", type=Path)
    model.add_argument("schedule", type=Path)
    model.add_argument("--tokens", required=True, type=int, help="One measured sequence-length context")
    report = sub.add_parser("score", help="Compare the experiment's frozen predictions with measurements")
    report.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "predict":
        result = compose(read_json(args.schedule), read_json(args.run / "profiles.json")[str(args.tokens)],
                         read_json(args.run / "idle.json"))
    else:
        result = score(args.run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
