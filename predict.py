"""Predict schedule timing from measured per-operation profiles."""

import argparse
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def operations(schedule):
    pending = {}
    for stream, steps in enumerate(schedule["streams"]):
        previous = None
        for index, step in enumerate(steps):
            if isinstance(step, str):
                step = {"op": step}
            identifier = step.get("id", f"{stream}.{index}")
            if identifier in pending:
                raise ValueError(f"Duplicate operation ID {identifier!r}")
            dependency = [previous] if previous is not None else []
            pending[identifier] = (stream, step, dependency + step.get("after", []))
            previous = identifier
    return pending


def predict(schedule, profiles, *, clock_mhz=None, validation=None):
    if clock_mhz is not None and (not math.isfinite(clock_mhz) or clock_mhz <= 0):
        raise ValueError("Clock must be positive and finite")
    work = operations(schedule)
    end_times = {}
    intervals = []
    while work:
        ready = [identifier for identifier, (_, _, after) in work.items() if all(
            dependency in end_times for dependency in after
        )]
        if not ready:
            raise ValueError(f"Missing or cyclic dependencies among {list(work)}")
        for identifier in ready:
            stream, step, after = work.pop(identifier)
            start = max((end_times[key] for key in after), default=0.0)
            if "idle_us" in step:
                name = "idle"
                duration = float(step["idle_us"])
                frequency = None
            else:
                name = step["op"]
                if name not in profiles:
                    raise ValueError(f"No measurements for {name!r}")
                profile = profiles[name]
                duration = profile["time_us"]
                frequency = profile["effective_clock_mhz"]
                if name == "gemm" and clock_mhz is not None and frequency is not None:
                    duration *= frequency / clock_mhz
                    frequency = clock_mhz
            if not math.isfinite(duration) or duration < 0:
                raise ValueError(f"Invalid duration for {identifier!r}")
            end_times[identifier] = start + duration
            intervals.append({
                "id": identifier, "op": name, "stream": stream, "start_us": start,
                "end_us": end_times[identifier], "time_us": duration,
                "effective_clock_mhz": frequency,
            })
    total = max(end_times.values(), default=0.0)
    active = [row for row in intervals if row["effective_clock_mhz"] is not None]
    active_time = sum(row["time_us"] for row in active)
    result = {
        "method": "isolated" if clock_mhz is None else "gemm-clock-replay",
        "total_us": total, "operations": sorted(intervals, key=lambda row: row["start_us"]),
        "effective_clock_mhz": sum(row["time_us"] * row["effective_clock_mhz"] for row in active)
        / active_time if active_time and len(schedule["streams"]) == 1 else None,
        "error_range": None,
        "assumptions": ["Isolated durations outside measured GEMM clock scaling",
                        "Independent progress on concurrent streams",
                        "Empirical residual range when supplied"],
    }

    return attach_error_range(result, validation)


def observed_interval(estimate, errors):
    if not errors:
        return None
    lo, hi = min(0, *errors), max(0, *errors)
    if lo <= -100:
        raise ValueError("Validation timing ratios must be positive")
    return [estimate / (1 + hi / 100), estimate / (1 + lo / 100)]


def attach_error_range(result, validation):
    if validation is None:
        return result
    if validation.get("method") != result["method"]:
        raise ValueError("Validation residuals must match the prediction method")
    errors = validation.get("signed_errors_pct", [])
    result["error_range"] = {
        "total_us": observed_interval(result["total_us"], errors),
        "source": "envelope of observed validation errors",
        "validation_count": len(errors), "scope": validation.get("scope"),
    }
    for row in result["operations"]:
        op_errors = validation.get("operation_signed_errors_pct", {}).get(row["op"], [])
        row["observed_time_range_us"] = observed_interval(row["time_us"], op_errors)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("--name", help="Entry in a frozen schedule split")
    clocks = parser.add_mutually_exclusive_group()
    clocks.add_argument("--clock-mhz", type=float, help="Effective clock measured in a short replay")
    clocks.add_argument("--energy-profile", type=Path, help="Measured free-clock duty profile")
    parser.add_argument("--validation", type=Path, help="Residual file from previously validated schedules")
    args = parser.parse_args()
    schedule = read_json(args.schedule)
    if args.name:
        schedule = schedule["held_out"][args.name]
    validation = read_json(args.validation) if args.validation else None
    try:
        profiles = read_json(args.profiles)["kernels"]
        if args.energy_profile:
            from energy import energy_prediction
            result = attach_error_range(
                energy_prediction(schedule, profiles, read_json(args.energy_profile)), validation,
            )
        else:
            result = predict(schedule, profiles, clock_mhz=args.clock_mhz, validation=validation)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
