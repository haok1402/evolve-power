"""Repeated random BF16 GEMMs with free H200 clocks."""

import argparse
import csv
import json
import os
from pathlib import Path
import socket
import time

import torch

from gpu_clock import Clock
from telemetry import Telemetry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=24)
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--gemms", type=int, default=48)
    parser.add_argument("--queue", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    properties = torch.cuda.get_device_properties(0)
    torch.cuda.init()
    clock = Clock()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    torch.manual_seed(749)
    with torch.cuda.stream(stream):
        a = torch.randn((args.size, args.size), device="cuda", dtype=torch.bfloat16)
        b = torch.randn_like(a)
        c = torch.empty_like(a)
        marks = torch.empty((2, 3), device="cuda", dtype=torch.int64)
        host_marks = torch.empty_like(marks, device="cpu", pin_memory=True)
        start_mark, end_mark = [row.data_ptr() for row in marks]
        stream_pointer = stream.cuda_stream
        torch.mm(a, b.T, out=c)
    stream.synchronize()

    with torch.cuda.graph(graph, stream=stream):
        clock.stamp(start_mark, stream_pointer)
        for _ in range(args.gemms):
            torch.mm(a, b.T, out=c)
        clock.stamp(end_mark, stream_pointer)

    metadata = {
        "node": socket.gethostname(), "pci_bus": clock.pci_bus.value.decode(),
        "uuid": str(properties.uuid), "gpu": properties.name,
        "job_id": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "seed": 749,
        "size": args.size, "gemms_per_graph": args.gemms, "graphs_per_batch": args.queue,
        "requested_seconds": args.seconds,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    telemetry = Telemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    rows = []
    try:
        epoch = time.monotonic_ns()
        with torch.cuda.stream(stream):
            while not rows or (time.monotonic_ns() - epoch) * 1e-9 < args.seconds:
                host_start = time.monotonic_ns()
                begin.record(stream)
                for _ in range(args.queue):
                    graph.replay()
                end.record(stream)
                host_marks.copy_(marks, non_blocking=True)
                stream.synchronize()
                host_end = time.monotonic_ns()
                (ticks_start, gpu_start, sm_start), (ticks_end, gpu_end, sm_end) = host_marks.tolist()
                rows.append({
                    "host_start_ns": host_start, "host_end_ns": host_end,
                    "elapsed_s": (host_end - epoch) * 1e-9,
                    "event_us_per_gemm": begin.elapsed_time(end) * 1000 / (args.queue * args.gemms),
                    "stamp_ns_per_gemm": (gpu_end - gpu_start) / args.gemms,
                    "stamp_cycles_per_gemm": (ticks_end - ticks_start) / args.gemms
                    if sm_start == sm_end and ticks_end > ticks_start else None,
                    "sm_start": sm_start, "sm_end": sm_end,
                })
    finally:
        telemetry.close()
    with (args.output / "timing.csv").open("w") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
