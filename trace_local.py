"""Use the same uninstrumented graph for timing and a short Nsight Systems trace."""

import argparse
import json
from pathlib import Path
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
    parser.add_argument("--name", default="serial_order")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--queue", type=int, default=8)
    args = parser.parse_args()
    streams = read_json(Path("schedules/split.json"))["held_out"][args.name]["streams"]
    torch.manual_seed(749)
    prepared = [{name: LOCAL_OPERATIONS[name]() for name in sorted(set(stream))} for stream in streams]
    torch.cuda.synchronize()
    clock = Clock()
    operations = [[local[name] for name in stream] for local, stream in zip(prepared, streams)]
    graph = Replay(clock, operations, 8)
    telemetry = Telemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    try:
        untraced = graph.measure_for(queue=8, seconds=2, phase="without-tracing")
        torch.cuda.cudart().cudaProfilerStart()
        traced = [{"phase": "with-tracing", **graph.measure(args.queue)} for _ in range(args.batches)]
        torch.cuda.cudart().cudaProfilerStop()
    finally:
        telemetry.close()
    write_rows(args.output / "timing.csv", untraced + traced)
    result = {
        "name": args.name, "periods_per_graph": 8, "operations": streams,
        "without_tracing_us": median(row["event_us_per_period"] for row in untraced[len(untraced) // 2 :]),
        "with_tracing_us": median(row["event_us_per_period"] for row in traced),
    }
    (args.output / "trace-metadata.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
