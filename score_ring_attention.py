"""Compare per-rank ring-attention predictions with paired GPU measurements."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from power_budget import relative_error
from predict import read_json


def load_rank(path):
    keys = ("metadata", "idle", "profiles", "predictions", "validation", "correctness", "controls")
    data = {key: read_json(path / f"{key}.json") for key in keys}
    intervals = path / "instrumented-intervals.json"
    if intervals.exists():
        data["intervals"] = read_json(intervals)
    return data


def per_rank_intervals(traces):
    transport = []
    overlap = []
    for item in traces:
        spans = item["intervals_us"]
        local_start, local_end = spans["local"]
        communication_start, communication_end = spans["transport"]
        overlap.append(max(0, min(local_end, communication_end) - max(local_start, communication_start)))
        transport.append(communication_end - communication_start)
    transport_us = median(transport)
    return {
        "overlap_us": median(overlap), "transport_us": transport_us,
        "transport_overlapped_pct": 100 * median(overlap) / transport_us,
        "instrumented_time_us": median(row["event_us_per_period"] for row in traces),
    }


def summarize(ranks):
    idle_w = [rank["idle"]["power_w"] for rank in ranks]
    cases = {}
    contrasts = {}
    for tokens, schedules in ranks[0]["validation"].items():
        cases[tokens] = {}
        for name in schedules:
            per_rank = [rank["validation"][tokens][name] for rank in ranks]
            actual_time, actual_energy, actual_incremental = [], [], []
            for measurements in zip(*per_rank, strict=True):
                length = max(row["time_us"] for row in measurements)
                energy_uj = sum(
                    row["active_board_energy_uj"] + idle * (length - row["time_us"])
                    for row, idle in zip(measurements, idle_w, strict=True)
                )
                actual_time.append(length)
                actual_energy.append(energy_uj)
                actual_incremental.append(sum(row["incremental_energy_uj"] for row in measurements))
            time_us, energy = median(actual_time), median(actual_energy)
            proposals = [rank["predictions"][tokens][name] for rank in ranks]
            predicted_time = max(row["time_us"] for row in proposals)
            capped_time = max(row["cap_model_time_us"] for row in proposals)
            incremental = sum(row["incremental_energy_uj"] for row in proposals)
            capped_energy = incremental + sum(idle_w) * capped_time
            clocks = [[row["effective_window_clock_mhz"] for row in measurements
                       if row["effective_window_clock_mhz"] is not None] for measurements in per_rank]
            result = {
                "time_us": time_us, "time_range_us": [min(actual_time), max(actual_time)],
                "pair_energy_mj": energy / 1000, "pair_incremental_energy_mj": median(actual_incremental) / 1000,
                "mean_board_w_per_gpu": energy / time_us / 2,
                "board_w_by_rank": [median(row["board_w"] for row in measurements) for measurements in per_rank],
                "clock_mhz_by_rank": [median(values) if values else None for values in clocks],
                "uncapped_time_us": predicted_time, "capped_time_us": capped_time,
                "capped_pair_energy_mj": capped_energy / 1000,
                "capped_mean_board_w_per_gpu": capped_energy / capped_time / 2,
                "incremental_energy_error_pct": relative_error(incremental, median(actual_incremental)),
                "capped_time_error_pct": relative_error(capped_time, time_us),
                "capped_energy_error_pct": relative_error(capped_energy, energy),
                "capped_power_error_pct": relative_error(capped_energy / capped_time, energy / time_us),
            }
            if name != "preloaded" and all("intervals" in rank for rank in ranks):
                result["interval_diagnostic"] = [
                    per_rank_intervals(rank["intervals"][tokens][name]) for rank in ranks
                ]
            cases[tokens][name] = result
        case = cases[tokens]
        isolated = sum(rank["profiles"][tokens]["exchange"]["incremental_energy_uj"] for rank in ranks)
        contrasts[tokens] = {
            "isolated_exchange_pair_incremental_mj": isolated / 1000,
            "serial_extra_pair_incremental_mj": case["serial_ring"]["pair_incremental_energy_mj"]
            - case["preloaded"]["pair_incremental_energy_mj"],
            "overlap_time_change_vs_serial_pct": relative_error(case["overlapped_ring"]["time_us"],
                                                                case["serial_ring"]["time_us"]),
            "overlap_energy_change_vs_serial_pct": relative_error(case["overlapped_ring"]["pair_energy_mj"],
                                                                  case["serial_ring"]["pair_energy_mj"]),
        }
    results = [row for schedule in cases.values() for row in schedule.values()]
    metrics = {}
    for field in ("capped_time_error_pct", "capped_energy_error_pct", "capped_power_error_pct"):
        errors = [abs(result[field]) for result in results]
        metrics[field] = {"mape_pct": mean(errors), "max_abs_pct": max(errors),
                          "within_2_pct": sum(error <= 2 for error in errors), "cases": len(errors)}
    correct = [proof for rank in ranks for case in rank["correctness"].values() for proof in case.values()]
    return {"cases": cases, "contrasts": contrasts, "metrics": metrics,
            "max_relative_rms": max(row["relative_rms"] for row in correct),
            "max_absolute_error": max(row["max_absolute"] for row in correct)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize([load_rank(args.run / f"rank-{rank}") for rank in range(2)]), indent=2))
