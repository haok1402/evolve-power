"""Same-node, two-GPU peer-copy or NCCL AllReduce calibration and validation."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import socket
from statistics import median
import time

import torch

from gpu_clock import Clock
from predict import predict, read_json
from replay import Replay, write_rows
from telemetry import Telemetry
from workloads import LOCAL_OPERATIONS, random_tensor


class PeerCopy:
    def __init__(self):
        if not torch.cuda.can_device_access_peer(0, 1):
            raise RuntimeError("This placement does not permit peer access")
        self.runtime = C.CDLL("libcudart.so.13")
        status = self.runtime.cudaDeviceEnablePeerAccess(1, 0)
        if status not in {0, 704}:  # 704 means that peer access was already enabled.
            raise RuntimeError(f"cudaDeviceEnablePeerAccess failed with status {status}")
        self.source = random_tensor((32 << 20,), "cuda:0")
        self.destination = torch.empty_like(self.source, device="cuda:1")
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

    def __call__(self):
        status = self.runtime.cudaMemcpyAsync(
            C.c_void_p(self.destination.data_ptr()), C.c_void_p(self.source.data_ptr()),
            C.c_size_t(self.source.nbytes), 3, C.c_void_p(torch.cuda.current_stream(0).cuda_stream),
        )
        if status:
            raise RuntimeError(f"cudaMemcpyAsync failed with status {status}")


class UniqueId(C.Structure):
    _fields_ = [("bytes", C.c_char * 128)]


class NcclCommunicator:
    def __init__(self, rendezvous, rank):
        self.lib = C.CDLL("libnccl.so.2")
        token = UniqueId()
        if rank == 0:
            self.call("ncclGetUniqueId", C.byref(token))
            temporary = rendezvous.with_suffix(".tmp")
            temporary.write_bytes(bytes(token))
            temporary.replace(rendezvous)
        else:
            deadline = time.monotonic() + 25
            while not rendezvous.is_file() and time.monotonic() < deadline:
                time.sleep(0.02)
            token = UniqueId.from_buffer_copy(rendezvous.read_bytes())
        self.comm = C.c_void_p()
        self.call("ncclCommInitRank", C.byref(self.comm), 2, token, rank)

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            self.lib.ncclGetErrorString.restype = C.c_char_p
            raise RuntimeError(f"{name} failed: {self.lib.ncclGetErrorString(status)!r}")

    def close(self):
        self.call("ncclCommDestroy", self.comm)


class AllReduce(NcclCommunicator):
    def __init__(self, rendezvous, rank):
        self.source = random_tensor((32 << 20,))
        self.destination = torch.empty_like(self.source)
        super().__init__(rendezvous, rank)

    def __call__(self):
        self.call(
            "ncclAllReduce", C.c_void_p(self.source.data_ptr()), C.c_void_p(self.destination.data_ptr()),
            C.c_size_t(self.source.numel()), 9, 0, self.comm,
            C.c_void_p(torch.cuda.current_stream().cuda_stream),
        )


def phase(graph, name, count):
    return [{"phase": name, **graph.measure(4)} for _ in range(count)]


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def benchmark(args, output, traffic, clock, variant):
    gemm = LOCAL_OPERATIONS["gemm"]()
    baseline = Replay(clock, [[gemm]], 32)
    traffic_only = Replay(clock, [[traffic]], 32)
    overlap = Replay(clock, [[gemm], [traffic]], 32)
    rows = phase(baseline, "baseline-start", args.batches)
    single = phase(traffic_only, "traffic-only", args.batches)
    rows.extend(single)
    rows.extend(phase(baseline, "baseline-middle", args.batches))
    rows.extend(phase(overlap, "same-gemm-overlap", args.batches))
    rows.extend(phase(baseline, "baseline-end", args.batches))
    write_rows(output / "calibration.csv", rows)

    frozen_name = "peer_overlap" if variant == "peer" else "collective_overlap"
    schedule = read_json(Path("schedules/split.json"))["held_out"][frozen_name]
    profiles = read_json(Path("runs/kernel-profiles.json"))["kernels"]
    profiles[variant] = {
        "time_us": median(row["event_us_per_period"] for row in single[len(single) // 2 :]),
        "effective_clock_mhz": None,
    }
    save(output / "prediction.json", {
        "schedule": frozen_name, **predict(schedule, profiles),
        "traffic_profile_gpu_seconds_one_rank": (single[-1]["host_end_ns"] - single[0]["host_start_ns"]) * 1e-9,
    })

    own_ops = {key: LOCAL_OPERATIONS[key]() for key in set(schedule["streams"][0])}
    operations = [[own_ops[key] for key in schedule["streams"][0]],
                  [traffic for _ in schedule["streams"][1]]]
    held_out = Replay(clock, operations, 8)
    rows = phase(held_out, "held-out", args.batches)
    intervals = Replay(clock, operations, 1, instrument=True)
    instrumented = [intervals.measure_operations() for _ in range(5)]
    write_rows(output / "validation.csv", rows)
    save(output / "truth.json", {
        "schedule": frozen_name, "time_us": median(row["event_us_per_period"] for row in rows[len(rows) // 2 :]),
        "instrumented": instrumented,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["peer", "allreduce"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--batches", type=int, default=72)
    args = parser.parse_args()
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    torch.manual_seed(749 + rank)
    peer_mode = args.variant == "peer"
    ordinal = 0 if peer_mode else rank
    torch.cuda.set_device(ordinal)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    clock = Clock(ordinal)
    if not peer_mode:
        args.output = args.output / f"rank-{rank}"
    args.output.mkdir(parents=True, exist_ok=True)
    rendezvous = Path(os.environ["TMPDIR"]) / "nccl-rendezvous.bin"
    traffic = PeerCopy() if peer_mode else AllReduce(rendezvous, rank)
    telemetry = Telemetry(clock.pci_bus.value)
    telemetry.start(args.output / "telemetry.csv")
    auxiliary = None
    if peer_mode:
        # The driver ordinal is independent of the calling thread's current context.
        other_bus = Clock(1).pci_bus.value
        auxiliary = Telemetry(other_bus)
        auxiliary.start(args.output / "peer-telemetry.csv")
    properties = torch.cuda.get_device_properties(ordinal)
    save(args.output / "metadata.json", {
        "variant": args.variant, "rank": rank, "node": socket.gethostname(),
        "gpu": properties.name, "uuid": str(properties.uuid), "pci_bus": clock.pci_bus.value.decode(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "payload_bytes": traffic.source.nbytes,
        "requested_nccl_algorithm": os.environ.get("NCCL_ALGO"), "job_id": os.environ.get("SLURM_JOB_ID"),
    })
    try:
        benchmark(args, args.output, traffic, clock, args.variant)
    finally:
        telemetry.close()
        if auxiliary:
            auxiliary.close()
        if isinstance(traffic, AllReduce):
            traffic.close()


if __name__ == "__main__":
    main()
