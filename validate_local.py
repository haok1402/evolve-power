"""Validate frozen schedules that can run on one GPU."""

import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch

from gpu_clock import Clock
from predict import predict, read_json
from replay import Replay, write_rows
from telemetry import Telemetry
from workloads import LOCAL_OPERATIONS


class GappedReplay:
    def __init__(self, clock, steps, ops):
        self.segments = []
        segment = []
        for step in steps:
            if isinstance(step, str):
                segment.append(ops[step])
            else:
                self.segments.append((Replay(clock, [segment], 1), step["idle_us"]))
                segment = []
        self.segments.append((Replay(clock, [segment], 1), 0))

    def measure_for(self, *, queue, seconds, phase):
        until = time.monotonic() + seconds
        rows = []
        while time.monotonic() < until:
            segments = []
            for graph, gap in self.segments:
                segments.append(graph.measure(1))
                if gap:
                    time.sleep(gap * 1e-6)
            first, last = segments[0], segments[-1]
            rows.append({
                "phase": phase, "host_start_ns": first["host_start_ns"],
                "host_end_ns": last["host_end_ns"], "gpu_start_ns": first["gpu_start_ns"],
                "gpu_end_ns": last["gpu_end_ns"],
                "event_us_per_period": (last["gpu_end_ns"] - first["gpu_start_ns"]) / 1000,
                "stamp_ns_per_period": None, "stamp_cycles_per_period": None,
                "sm_start": None, "sm_end": None,
            })
        return rows


def store(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def run(args, clock, local, profiles):
    baseline = Replay(clock, [[LOCAL_OPERATIONS["gemm"]()]], 48)
    rows = []
    truth = {}
    for name, schedule in local.items():
        streams = schedule["streams"]
        names = [sorted({step for step in stream if isinstance(step, str)}) for stream in streams]
        ops = [{key: LOCAL_OPERATIONS[key]() for key in keys} for keys in names]
        gapped = any(isinstance(step, dict) for stream in streams for step in stream)
        if gapped:
            replay = GappedReplay(clock, streams[0], ops[0])
        else:
            operations = [[local_ops[key] for key in stream] for local_ops, stream in zip(ops, streams)]
            replay = Replay(clock, operations, 8)
        rows.extend(baseline.measure_for(queue=4, seconds=1, phase=f"{name}/baseline-before"))
        short = replay.measure_for(queue=4, seconds=args.short_seconds, phase=f"{name}/short")
        rows.extend(short)
        short_us = median(row["event_us_per_period"] for row in short)
        clocks = [1000 * row["stamp_cycles_per_period"] / row["stamp_ns_per_period"]
                  for row in short if row["stamp_cycles_per_period"]]
        clock_hint = median(clocks) if clocks and len(streams) == 1 else None
        short_prediction = {
            "time_us": short_us,
            "effective_clock_mhz": clock_hint,
            "gpu_seconds": (short[-1]["host_end_ns"] - short[0]["host_start_ns"]) * 1e-9,
        }
        if clock_hint:
            short_prediction["gemm_clock_scaling"] = predict(schedule, profiles, clock_mhz=clock_hint)
        store(args.output / f"{name}-short-prediction.json", short_prediction)

        rows.extend(baseline.measure_for(queue=4, seconds=1, phase=f"{name}/baseline-middle"))
        sample = replay.measure_for(queue=8, seconds=args.seconds, phase=f"{name}/validation")
        rows.extend(sample)
        values = [row["event_us_per_period"] for row in sample[len(sample) // 2 :]]
        truth[name] = {"time_us": median(values), "window_min_us": min(values), "window_max_us": max(values)}
        if not gapped:
            instrumented = Replay(clock, operations, 1, instrument=True)
            replay.measure_for(queue=4, seconds=0.5, phase=f"{name}/trace-conditioning")
            truth[name]["instrumented"] = [instrumented.measure_operations() for _ in range(5)]
        rows.extend(baseline.measure_for(queue=4, seconds=1, phase=f"{name}/baseline-after"))
        store(args.output / "truth.json", truth)
        write_rows(args.output / "timing.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--short-seconds", type=float, default=0.5)
    parser.add_argument("--schedules", type=Path, default=Path("schedules/split.json"))
    args = parser.parse_args()
    frozen_predictions = read_json(args.predictions)
    local = {
        name: schedule for name, schedule in read_json(args.schedules)["held_out"].items()
        if name in frozen_predictions
    }
    for schedule in local.values():
        for stream in schedule["streams"]:
            for op in stream:
                if isinstance(op, str) and op not in LOCAL_OPERATIONS:
                    raise ValueError(f"No single-GPU implementation for {op}")
    if not local:
        raise ValueError("No prewritten predictions for the frozen schedules")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(749)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    clock = Clock()
    properties = torch.cuda.get_device_properties(0)
    store(args.output / "metadata.json", {
        "gpu": properties.name, "uuid": str(properties.uuid), "pci_bus": clock.pci_bus.value.decode(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "seed": 749, "validation_seconds": args.seconds, "short_seconds": args.short_seconds,
        "schedules": list(local),
    })
    telemetry = Telemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    try:
        run(args, clock, local, read_json(args.profiles)["kernels"])
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()
