"""Measure and predict board power for data-dependent BF16 transformer blocks."""

import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import socket
from statistics import linear_regression, mean, median
import time

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from gpu_clock import Clock
from power_budget import compose, transformer_schedule
from predict import read_json
from replay import Replay, write_rows
from telemetry import Telemetry


def random(shape, scale=1.0):
    data = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    return data.mul_(scale)


class Block:
    """Pre-norm causal attention and a GELU feed-forward network."""

    def __init__(self, config):
        hidden, heads, ffn = (config[key] for key in ("hidden", "heads", "ffn"))
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.ffn = ffn
        inputs, outputs = (hidden, hidden, hidden, ffn), (3 * hidden, hidden, ffn, hidden)
        self.qkv, self.out, self.up, self.down = [
            random((destination, source), 1 / math.sqrt(source)).T
            for source, destination in zip(inputs, outputs, strict=True)
        ]
        self.norm1 = torch.ones(hidden, device="cuda", dtype=torch.bfloat16)
        self.norm2 = torch.ones_like(self.norm1)

    def attend(self, qkv):
        tokens = qkv.shape[0]
        q, k, v = qkv.view(tokens, 3, self.heads, self.head_dim).unbind(dim=1)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            output = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0), is_causal=True,
            )
        return output[0].transpose(0, 1).reshape(tokens, self.hidden)

    def attention_path(self, x):
        norm = F.layer_norm(x, (self.hidden,), self.norm1)
        attention = self.attend(torch.mm(norm, self.qkv))
        return torch.add(x, torch.mm(attention, self.out))

    def mlp_path(self, x):
        norm = F.layer_norm(x, (self.hidden,), self.norm2)
        act = F.gelu(torch.mm(norm, self.up), approximate="tanh")
        return torch.add(x, torch.mm(act, self.down))

    def forward(self, x):
        return self.mlp_path(self.attention_path(x))

    def isolated(self, tokens):
        h = self.hidden
        x, y = random((tokens, h)), random((tokens, h))
        qkv = random((tokens, 3 * h))
        act = random((tokens, self.ffn))
        return {
            "norm1": partial(F.layer_norm, x, (h,), self.norm1),
            "qkv": partial(torch.mm, x, self.qkv),
            "sdpa": partial(self.attend, qkv),
            "out": partial(torch.mm, y, self.out),
            "resid1": partial(torch.add, x, y),
            "norm2": partial(F.layer_norm, y, (h,), self.norm2),
            "up": partial(torch.mm, y, self.up),
            "gelu": partial(F.gelu, act, approximate="tanh"),
            "down": partial(torch.mm, act, self.down),
            "resid2": partial(torch.add, y, x),
        }


class PowerTelemetry(Telemetry):
    def __init__(self, bus):
        super().__init__(bus)
        self.samples = []

    def read(self):
        sample = super().read()
        self.samples.append(sample)
        return sample


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def energy_slope(samples):
    usable = [row for row in samples if row["energy_j"] is not None]
    if len(usable) < 8:
        raise RuntimeError("Fewer than eight NVML cumulative energy samples in the measurement window")
    epoch, offset = usable[0]["host_ns"], usable[0]["energy_j"]
    return linear_regression(
        [(row["host_ns"] - epoch) * 1e-9 for row in usable],
        [row["energy_j"] - offset for row in usable],
    ).slope


def idle_reference(telemetry):
    # Observe the idle board state as part of this measurement.
    start = time.monotonic_ns()
    time.sleep(2.2)
    end = time.monotonic_ns()
    samples = [row for row in telemetry.samples if start + 1_000_000_000 <= row["host_ns"] <= end]
    return {
        "power_w": energy_slope(samples), "host_start_ns": start, "host_end_ns": end,
        "nvml_w": median(row["power_w"] for row in samples if row["power_w"] is not None),
        "temperature_c": median(row["gpu_c"] for row in samples if row["gpu_c"] is not None),
        "cap_w": median(row["cap_w"] for row in samples if row["cap_w"] is not None),
        "memory_clock_mhz": median(row["memory_mhz"] for row in samples if row["memory_mhz"] is not None),
    }


def phase(graph, telemetry, name, seconds, idle_w, rows):
    queue = 8
    batch = graph.measure_for(queue=queue, seconds=seconds, phase=name)
    rows.extend(batch)
    return phase_statistics(batch, graph.periods_per_graph * queue, telemetry, idle_w)


def phase_statistics(batch, periods_per_batch, telemetry, idle_w):
    cutoff = batch[0]["host_start_ns"] + 1_000_000_000
    late = [row for row in batch if row["host_start_ns"] >= cutoff]
    start, end = late[0]["host_start_ns"], late[-1]["host_end_ns"]
    sensors = [row for row in telemetry.samples if start <= row["host_ns"] <= end]
    average_w = energy_slope(sensors)
    event_us = mean(row["event_us_per_period"] for row in late)
    wall_us = (1e-3 * (end - start)) / (len(late) * periods_per_batch)
    energy_uj = (average_w - idle_w) * wall_us
    clocks = [1000 * row["stamp_cycles_per_period"] / row["stamp_ns_per_period"]
              for row in late if row["stamp_cycles_per_period"] is not None]
    return {
        "time_us": event_us, "elapsed_wall_us_per_period": wall_us,
        "device_duty": event_us / wall_us, "board_w": average_w,
        "nvml_w": median(row["power_w"] for row in sensors if row["power_w"] is not None),
        "active_board_w": idle_w + energy_uj / event_us,
        "incremental_energy_uj": energy_uj, "active_board_energy_uj": energy_uj + idle_w * event_us,
        "effective_window_clock_mhz": median(clocks) if clocks else None,
        "temperature_c": median(row["gpu_c"] for row in sensors if row["gpu_c"] is not None),
        "samples": len(sensors), "phase_seconds": (end - batch[0]["host_start_ns"]) * 1e-9,
    }


def prediction(spec, profiles, idle):
    return {
        name: compose(transformer_schedule(case["layout"]), profiles[str(case["tokens"])], idle)
        for name, case in spec["held_out"].items()
    }


def validation_graph(clock, block, second, tokens, layout, seed):
    torch.manual_seed(seed)
    a, b = random((tokens, block.hidden)), random((tokens, block.hidden))

    def serial():
        block.forward(a)
        return block.forward(b)

    def interleaved():
        a_mid, b_mid = block.attention_path(a), block.attention_path(b)
        block.mlp_path(a_mid)
        return block.mlp_path(b_mid)

    def stack():
        return second.forward(block.forward(a))

    builders = {
        "single": [[partial(block.forward, a)]],
        "attention": [[partial(block.attention_path, a)]],
        "serial": [[serial]], "interleaved": [[interleaved]], "stack": [[stack]],
        "overlap": [[partial(block.forward, a)], [partial(block.forward, b)]],
    }
    return Replay(clock, builders[layout], 4)


def run(args, spec, block, second, clock, telemetry):
    idle = idle_reference(telemetry)
    save(args.output / "idle.json", idle)
    rows, profiles, controls, measured = [], {}, {}, {}
    # Repeated calibration control, independent of the frozen forward schedules.
    baseline = Replay(clock, [[block.isolated(4096)["out"]]], 16)

    def baseline_phase(label):
        controls[label] = phase(baseline, telemetry, f"control-{label}", args.seconds, idle["power_w"], rows)
        save(args.output / "controls.json", controls)

    baseline_phase("begin")
    for index, tokens in enumerate(spec["calibration_lengths"]):
        seen = {}
        for name, operation in block.isolated(tokens).items():
            graph = Replay(clock, [[operation]], 16)
            seen[name] = phase(graph, telemetry, f"calibrate-{tokens}-{name}", args.seconds, idle["power_w"], rows)
        profiles[str(tokens)] = seen
        save(args.output / "profiles.json", profiles)
        write_rows(args.output / "timing.csv", rows)
        if index + 1 < len(spec["calibration_lengths"]):
            baseline_phase("middle")
    baseline_phase("before-validation")
    save(args.output / "predictions.json", prediction(spec, profiles, idle))

    graphs = {}
    for index, name in enumerate(spec["validation_order"]):
        if name not in graphs:
            config = spec["held_out"][name]
            graphs[name] = validation_graph(
                clock, block, second, config["tokens"], config["layout"],
                spec["seed"] + 1,
            )
        result = phase(graphs[name], telemetry, f"validate-{index:02d}-{name}",
                       args.seconds, idle["power_w"], rows)
        measured.setdefault(name, []).append(result)
        save(args.output / "validation.json", measured)
        write_rows(args.output / "timing.csv", rows)
    baseline_phase("end")
    write_rows(args.output / "timing.csv", rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    args = parser.parse_args()
    if args.seconds < 2.3:
        parser.error("Power phases must leave at least 1.3 s after the first second is excluded")
    spec = read_json(args.spec)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(spec["seed"])
    first, second = Block(spec), Block(spec)
    torch.cuda.synchronize()
    clock = Clock()
    device = torch.cuda.get_device_properties(0)
    save(args.output / "metadata.json", {
        "job_id": os.environ.get("SLURM_JOB_ID"), "node": socket.gethostname(),
        "uuid": str(device.uuid), "gpu": device.name, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "seconds_per_phase": args.seconds, "fixture": spec,
    })
    telemetry = PowerTelemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    try:
        run(args, spec, first, second, clock, telemetry)
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()
