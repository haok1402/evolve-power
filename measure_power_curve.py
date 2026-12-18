"""Hold logical operations fixed and vary buffer residency on one GPU."""

import argparse
from functools import partial
import os
from pathlib import Path
import socket

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from gpu_clock import Clock
from power_curve import predict_curve
from predict import read_json
from replay import Replay, write_rows
from transformer_power import PowerTelemetry, idle_reference, phase, phase_statistics, save
from workloads import LOCAL_OPERATIONS, random_tensor


def buffers(tensor, versions):
    return [tensor, *(tensor.clone() for _ in range(versions - 1))]


def sdpa(q, k, v):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def workloads(versions):
    norm_input = buffers(random_tensor((1024, 4096)), versions)
    weight = random_tensor((4096,))
    norm = [partial(F.layer_norm, tensor, (4096,), weight) for tensor in norm_input]
    shape = (1, 16, 2048, 128)
    qkv = [buffers(random_tensor(shape), versions) for _ in range(3)]
    attention = [partial(sdpa, q, k, v) for q, k, v in zip(*qkv, strict=True)]
    return {"norm": norm, "attention": attention, "gemm": [LOCAL_OPERATIONS["gemm"]()] * versions}


def benchmark(out, spec, clock, telemetry):
    idle = idle_reference(telemetry)
    save(out / "idle.json", idle)
    operations = workloads(spec["buffer_versions"])
    graphs = {pattern: {} for pattern in spec["variant_order"]}
    calls_per_period = spec["calls_per_period"]
    if spec["buffer_versions"] != calls_per_period:
        raise ValueError("Each graph period must span one rotation through the buffer versions")
    periods, queue = spec["periods_per_graph"], spec["graphs_per_batch"]
    if queue != 8:
        raise ValueError("Use eight replays per batch to match isolated calibration")
    for pattern, cases in graphs.items():
        cases.update({
            op: Replay(clock, [callbacks if pattern == "rotate" else [callbacks[0]] * calls_per_period], periods)
            for op, callbacks in operations.items()
        })

    timing, controls, observed = [], {}, []
    profiles = {pattern: {} for pattern in graphs}
    for pattern, cases in graphs.items():
        for name, graph in cases.items():
            profiles[pattern][name] = {
                **phase(graph, telemetry, f"calibrate-{pattern}-{name}",
                        spec["calibration_seconds"], idle["power_w"], timing),
                "calls_per_period": calls_per_period,
            }
    save(out / "profiles.json", profiles)

    calls_per_batch = calls_per_period * periods * queue
    schedule = []
    for op in spec["held_out_order"]:
        experienced_us = profiles["reuse"][op]["elapsed_wall_us_per_period"] * periods * queue
        batches = max(1, round(spec["nominal_segment_seconds"] * 1e6 / experienced_us))
        schedule.append({"op": op, "calls": batches * calls_per_batch})
    save(out / "operations.json", schedule)
    guesses = {pattern: predict_curve(schedule, measurements) for pattern, measurements in profiles.items()}
    save(out / "predictions.json", {**guesses, "ops_only": guesses["reuse"]})

    baseline = graphs["reuse"]["gemm"]
    for index, pattern in enumerate(spec["variant_order"]):
        controls[str(index)] = phase(baseline, telemetry, f"control-{index}",
                                     spec["calibration_seconds"], idle["power_w"], timing)
        slots = []
        for position, row in enumerate(schedule):
            name = row["op"]
            graph = graphs[pattern][name]
            label = f"trial-{index}-{pattern}-{position}-{name}"
            batch = [{"phase": label, **graph.measure(queue)} for _ in range(row["calls"] // calls_per_batch)]
            timing.extend(batch)
            slots.append({
                **row, **phase_statistics(batch, periods * queue, telemetry, idle["power_w"]),
                "host_start_ns": batch[0]["host_start_ns"], "host_end_ns": batch[-1]["host_end_ns"],
            })
        observed.append({"trial": index, "pattern": pattern, "segments": slots})
        save(out / "observed.json", observed)
        write_rows(out / "timing.csv", timing)
    controls["end"] = phase(baseline, telemetry, "control-end", spec["calibration_seconds"], idle["power_w"], timing)
    save(out / "controls.json", controls)
    write_rows(out / "timing.csv", timing)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = read_json(args.spec)
    torch.manual_seed(spec["seed"])
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    clock = Clock()
    device = torch.cuda.get_device_properties(0)
    save(args.output / "metadata.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "node": socket.gethostname(),
        "gpu": device.name, "uuid": str(device.uuid), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "spec": spec,
    })
    telemetry = PowerTelemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    try:
        benchmark(args.output, spec, clock, telemetry)
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()
