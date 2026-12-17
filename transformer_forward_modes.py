"""Pair grad-free and activation-saving transformer forwards on one H200."""

import argparse
import os
from pathlib import Path
import socket
from statistics import median

import torch

from gpu_clock import Clock
from predict import read_json
from replay import Replay, write_rows
from transformer_power import Block, PowerTelemetry, idle_reference, phase, random, save


def compare(args, block, clock, telemetry, spec, idle):
    results, rows = {}, []
    for tokens in spec["calibration_lengths"]:
        torch.manual_seed(spec["seed"] + 1)
        data = random((tokens, block.hidden)).requires_grad_(True)
        retained = []

        @torch.inference_mode()
        def infer():
            return block.forward(data)

        @torch.enable_grad()
        def train():
            output = block.forward(data)
            retained.append(output)
            return output

        inference = Replay(clock, [[infer]], 4)
        training = Replay(clock, [[train]], 4)
        if not retained or not all(output.grad_fn is not None for output in retained):
            raise RuntimeError("The training forward did not record grad-enabled outputs")
        samples = {"inference": [], "training_forward": []}
        for index, mode in enumerate(("inference", "training_forward", "inference", "training_forward", "inference")):
            measured = phase(inference if mode == "inference" else training,
                             telemetry, f"{tokens}-{index}-{mode}", args.seconds, idle["power_w"], rows)
            samples[mode].append(measured)
        metrics = {mode: {field: median(row[field] for row in frames)
                         for field in ("time_us", "active_board_w", "active_board_energy_uj", "temperature_c")}
                   for mode, frames in samples.items()}
        results[str(tokens)] = {"by_mode": metrics, "samples": samples,
                                "retained_outputs": len(retained)}
        save(args.output / "forward-modes.json", results)
        write_rows(args.output / "timing.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = read_json(args.reference / "metadata.json")
    spec = reference["fixture"]
    predictions = read_json(args.reference / "predictions.json")
    save(args.output / "reference-predictions.json", {
        mode: {str(tokens): predictions[f"forward_{tokens}"] for tokens in spec["calibration_lengths"]}
        for mode in ("inference", "training_forward")
    })

    torch.manual_seed(spec["seed"])
    block = Block(spec)
    for parameter in (block.qkv, block.out, block.up, block.down, block.norm1, block.norm2):
        parameter.requires_grad_(True)
    torch.cuda.synchronize()
    clock = Clock()
    device = torch.cuda.get_device_properties(0)
    save(args.output / "metadata.json", {
        "job_id": os.environ.get("SLURM_JOB_ID"), "node": socket.gethostname(),
        "uuid": str(device.uuid), "gpu": device.name, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "seconds_per_phase": args.seconds, "fixture": spec,
        "original_power_run": str(args.reference), "original_gpu_uuid": reference["uuid"],
        "modes": ["inference", "autograd forward with activations retained"],
    })
    telemetry = PowerTelemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    try:
        idle = idle_reference(telemetry)
        save(args.output / "idle.json", idle)
        compare(args, block, clock, telemetry, spec, idle)
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()
