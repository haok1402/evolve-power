"""Steady-state board energy balance calibrated from free-running duty sweeps."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from predict import predict, read_json
from summarize_noise import mid, read_csv


def duty_profile(path):
    rows = read_csv(path / "timing.csv")
    telemetry = read_csv(path / "telemetry.csv")
    phases = defaultdict(list)
    for row in rows:
        phases[row["phase"]].append(row)

    first_launch = int(rows[0]["host_start_ns"])
    idle = [row for row in telemetry if int(row["host_ns"]) < first_launch and row["power_w"]]
    if not idle:
        raise ValueError("No board power sample before the first duty phase")
    idle_w = mid(idle, "power_w")
    cap_w = mid(telemetry, "cap_w")
    points = []
    for phase, samples in phases.items():
        start = int(samples[0]["host_start_ns"])
        finish = int(samples[-1]["host_end_ns"])
        late = [row for row in samples if int(row["host_start_ns"]) >= (start + finish) // 2]
        left = int(late[0]["host_start_ns"])
        monitors = [row for row in telemetry if left <= int(row["host_ns"]) <= finish]
        active = sum(int(row["gpu_end_ns"]) - int(row["gpu_start_ns"]) for row in late)
        duty = active / (finish - left)
        clock = median(1000 * float(row["stamp_cycles_per_period"]) / float(row["stamp_ns_per_period"])
                       for row in late if row["stamp_cycles_per_period"])
        board_w = mid(monitors, "power_w")
        duration = mid(late, "event_us_per_period")
        points.append({
            "phase": phase, "gap_us": int(late[0]["requested_gap_us"]), "duty": duty,
            "board_power_w": board_w, "temperature_c": mid(monitors, "gpu_c"), "clock_mhz": clock,
            "time_us": duration, "dynamic_energy_uj": (board_w - idle_w) / duty * duration,
            "seconds": (finish - start) * 1e-9,
        })
    return {
        "source": str(path), "metadata": read_json(path / "metadata.json"),
        "idle_power_w": idle_w, "idle_power_sample_count": len(idle),
        "cap_w": cap_w, "gemm": points,
    }


def energy_prediction(schedule, profiles, calibration, *, cap_w=None):
    idle = calibration["idle_power_w"]
    cap = calibration["cap_w"] if cap_w is None else cap_w
    by_clock = defaultdict(list)
    for point in calibration["gemm"]:
        by_clock[point["clock_mhz"]].append(point["dynamic_energy_uj"])
    points = [{"clock_mhz": key, "dynamic_energy_uj": median(by_clock[key])} for key in sorted(by_clock)]
    clocks = [point["clock_mhz"] for point in points]
    fixed = {
        name: (median(row["power_w"] for row in profile["measurements"]) - idle) * profile["time_us"]
        for name, profile in profiles.items() if name != "gemm"
    }

    def at_clock(clock):
        upper = min(max(bisect_right(clocks, clock), 1), len(points) - 1)
        low, high = points[upper - 1], points[upper]
        weight = (clock - low["clock_mhz"]) / (high["clock_mhz"] - low["clock_mhz"])
        gemm_uj = low["dynamic_energy_uj"] + weight * (high["dynamic_energy_uj"] - low["dynamic_energy_uj"])
        result = predict(schedule, profiles, clock_mhz=clock)
        dynamic = sum(
            gemm_uj if row["op"] == "gemm" else fixed.get(row["op"], 0)
            for row in result["operations"]
        )
        if result["total_us"] <= 0:
            raise ValueError("Energy model requires a nonempty period")
        return result, idle + dynamic / result["total_us"]

    if len(set(clocks)) < 2:
        raise ValueError("Energy balance needs at least two distinct measured clocks")
    feasible = None
    for clock in reversed(sorted(set(clocks))):
        result, power = at_clock(clock)
        if power <= cap:
            feasible = clock
            break
    if feasible is None:
        raise ValueError("No feasible clock in the measured power bracket")
    maximum = max(clocks)
    scope = "upper edge of calibrated clock range"
    if feasible < maximum:
        lo = feasible
        hi = min(clock for clock in clocks if clock > lo)
        while hi - lo > 0.01:
            middle = (lo + hi) / 2
            if at_clock(middle)[1] <= cap:
                lo = middle
            else:
                hi = middle
        feasible = lo
        scope = "interpolated inside measured clock range"
    result, power = at_clock(feasible)
    result.update({
        "method": "steady-energy-balance", "predicted_board_power_w": power,
        "gemm_effective_clock_mhz": feasible, "clock_scope": scope,
        "assumptions": [
            "Linear interpolation of measured GEMM energy in effective clock",
            "Other operations retain their measured duration and incremental energy",
            "Concurrent operations make independent progress and add their incremental energy",
            "A common idle board power is charged once over the period",
            "Clock history and thermal changes are outside the model",
        ],
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("duty_run", type=Path)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--profiles", type=Path)
    args = parser.parse_args()
    calibration = duty_profile(args.duty_run)
    if args.schedule is None:
        print(json.dumps(calibration, indent=2))
        return
    if args.profiles is None:
        parser.error("--profiles is required with --schedule")
    profiles = read_json(args.profiles)["kernels"]
    result = {}
    for name, schedule in read_json(args.schedule)["held_out"].items():
        result[name] = {"isolated": predict(schedule, profiles)}
        try:
            result[name]["energy"] = energy_prediction(schedule, profiles, calibration)
        except ValueError as error:
            result[name]["energy_error"] = str(error)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
