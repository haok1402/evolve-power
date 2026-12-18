"""Run frozen power predictions against new causal ring-attention sizes."""

import argparse
from functools import partial
import os
from pathlib import Path
import socket

import torch

from gpu_clock import Clock
from predict import read_json
from replay import Replay, write_rows
from ring_attention_power import RingAttention, measure
from traffic import NcclCommunicator, save
from transformer_power import PowerTelemetry, idle_reference
from workloads import LOCAL_OPERATIONS


def validate(output, spec, fixture, predictions, clock, comm, rank, sync, telemetry):
    idle = idle_reference(telemetry)
    save(output / "idle.json", idle)
    timing, controls, short, truth, proofs = [], {}, {}, {}, {}
    baseline = Replay(clock, [[LOCAL_OPERATIONS["gemm"]()]], 32)

    def record(graph, name, seconds):
        return measure(graph, name, rank, sync, seconds, telemetry, idle["power_w"], timing)

    controls["start"] = record(baseline, "baseline-start", 3)
    for tokens in spec["held_out_tokens"]:
        key = str(tokens)
        layer = RingAttention(fixture, tokens, rank, comm)
        short[key], truth[key], proofs[key] = {}, {}, {}
        for layout in spec["layouts"]:
            if layout not in predictions[key]:
                raise ValueError(f"Missing frozen prediction for {tokens} / {layout}")
            proofs[key][layout] = layer.check(layout, fixture)
            graph = Replay(clock, [[partial(layer.forward, layout)]], 8)
            short[key][layout] = record(graph, f"{tokens}-{layout}-short", spec["short_seconds"])
            save(output / "short-predictions.json", short)
            baseline.measure(8)
            truth[key][layout] = record(graph, f"{tokens}-{layout}-validation", spec["validation_seconds"])
            save(output / "validation.json", truth)
            save(output / "correctness.json", proofs)
        controls[key] = record(baseline, f"baseline-after-{tokens}", 3)
        save(output / "controls.json", controls)
        write_rows(output / "timing.csv", timing)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    spec = read_json(args.spec)
    predictions = read_json(args.predictions)
    fixture = read_json(Path(spec["anchor_run"]) / "rank-0/metadata.json")["config"]
    if set(predictions) != set(map(str, spec["held_out_tokens"])):
        raise ValueError("Frozen predictions and validation lengths differ")

    rank = int(os.environ["SLURM_PROCID"])
    output = args.run / f"rank-{rank}"
    output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        save(args.run / "frozen-predictions.json", predictions)
    sync = Path(os.environ["TMPDIR"])
    torch.cuda.set_device(rank)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    clock = Clock(rank)
    device = torch.cuda.get_device_properties(rank)
    save(output / "metadata.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "node": socket.gethostname(), "rank": rank,
        "uuid": str(device.uuid), "gpu": device.name, "torch": torch.__version__, "spec": spec,
    })
    comm = NcclCommunicator(sync / "model-rendezvous.bin", rank)
    telemetry = PowerTelemetry(clock.pci_bus.value)
    telemetry.start(output / "telemetry.csv")
    try:
        validate(output, spec, fixture, predictions, clock, comm, rank, sync, telemetry)
    finally:
        telemetry.close()
        comm.close()


if __name__ == "__main__":
    main()
