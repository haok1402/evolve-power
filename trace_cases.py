"""Trace a short section of several serial schedules on the same CUDA device."""

import argparse
import json
import os
from pathlib import Path
import socket
from statistics import median

import torch

from gpu_clock import Clock
from predict import read_json
from replay import Replay, write_rows
from telemetry import Telemetry
from workloads import LOCAL_OPERATIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("schedules", type=Path)
    parser.add_argument("section", choices=["calibration", "held_out"])
    parser.add_argument("--precondition", type=float, default=2)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    schedules = read_json(args.schedules)[args.section]
    if args.section == "held_out":
        if args.predictions is None or set(read_json(args.predictions)) != set(schedules):
            parser.error("Held-out validation requires prewritten predictions for every schedule")
    for schedule in schedules.values():
        if len(schedule["streams"]) != 1 or any(not isinstance(op, str) for op in schedule["streams"][0]):
            parser.error("This tracer requires a continuous serial schedule")
    torch.manual_seed(749)
    options = sorted({op for schedule in schedules.values() for op in schedule["streams"][0]})
    operations = {name: LOCAL_OPERATIONS[name]() for name in options}
    torch.cuda.synchronize()
    clock = Clock()
    baseline = Replay(clock, [[operations["gemm"]]], 32)
    graphs = {name: Replay(clock, [[operations[op] for op in schedule["streams"][0]]], 8)
              for name, schedule in schedules.items()}
    properties = torch.cuda.get_device_properties(0)
    summary = {
        "job": os.environ.get("SLURM_JOB_ID"), "node": socket.gethostname(),
        "uuid": str(properties.uuid), "gpu": properties.name, "torch": torch.__version__,
        "precondition_seconds": args.precondition, "section": args.section, "captures": [],
    }
    rows = []
    telemetry = Telemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    try:
        for index, (name, graph) in enumerate(graphs.items()):
            rows.extend(baseline.measure_for(queue=8, seconds=1, phase=f"{name}/baseline-before"))
            before = graph.measure_for(queue=8, seconds=args.precondition, phase=f"{name}/window")
            rows.extend(before)
            torch.cuda.cudart().cudaProfilerStart()
            with torch.cuda.nvtx.range(f"power-case/{name}"):
                samples = graph.measure_for(queue=8, seconds=0.18, phase=f"{name}/trace")
            torch.cuda.cudart().cudaProfilerStop()
            rows.extend(samples)
            summary["captures"].append({
                "ordinal": index, "name": name, "operations": schedules[name]["streams"][0],
                "periods_per_graph": graph.periods_per_graph,
                "without_tracing_us": median(item["event_us_per_period"] for item in before[len(before) // 2:]),
                "with_tracing_us": median(item["event_us_per_period"] for item in samples[len(samples) // 2:]),
            })
            rows.extend(baseline.measure_for(queue=8, seconds=1, phase=f"{name}/baseline-after"))
            (args.output / "case-metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
            write_rows(args.output / "timing.csv", rows)
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()
