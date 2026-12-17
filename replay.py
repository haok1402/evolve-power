"""CUDA Graph periods with event timing and a counter pair around the final replay."""

import csv
import time

import torch


class Replay:
    def __init__(self, clock, streams, periods_per_graph, *, instrument=False):
        # Captured kernels keep pointers, so retain the closures that own their buffers.
        self.operations = streams
        self.stream = torch.cuda.Stream()
        self.workers = [self.stream, *(torch.cuda.Stream() for _ in streams[1:])]
        self.periods_per_graph = periods_per_graph
        self.graph = torch.cuda.CUDAGraph()
        self.begin = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.anchor = external_event() if instrument else None
        self.operation_events = []
        if instrument and periods_per_graph != 1:
            raise ValueError("Operation timing requires exactly one period per replay")
        with torch.cuda.stream(self.stream):
            self.marks = torch.empty((2, 3), device="cuda", dtype=torch.int64)
            self.host_marks = torch.empty_like(self.marks, device="cpu", pin_memory=True)
            for operations in streams:
                for operation in operations:
                    operation()
        self.stream.synchronize()
        start_mark, end_mark = [row.data_ptr() for row in self.marks]
        with torch.cuda.graph(self.graph, stream=self.stream):
            clock.stamp(start_mark, self.stream.cuda_stream)
            if self.anchor:
                self.anchor.record(self.stream)
            for _ in range(periods_per_graph):
                for worker in self.workers[1:]:
                    worker.wait_stream(self.stream)
                for stream, (worker, operations) in enumerate(zip(self.workers, streams)):
                    with torch.cuda.stream(worker):
                        for index, operation in enumerate(operations):
                            if not instrument:
                                operation()
                                continue
                            begin, end = external_event(), external_event()
                            begin.record(worker)
                            operation()
                            end.record(worker)
                            self.operation_events.append((stream, index, begin, end))
                for worker in self.workers[1:]:
                    self.stream.wait_stream(worker)
            clock.stamp(end_mark, self.stream.cuda_stream)

    def measure(self, queue):
        start = time.monotonic_ns()
        with torch.cuda.stream(self.stream):
            self.begin.record()
            for _ in range(queue):
                self.graph.replay()
            self.end.record()
            self.host_marks.copy_(self.marks, non_blocking=True)
            self.stream.synchronize()
        end = time.monotonic_ns()
        (cycle_start, nanos_start, sm_start), (cycle_end, nanos_end, sm_end) = self.host_marks.tolist()
        return {
            "host_start_ns": start, "host_end_ns": end,
            "gpu_start_ns": nanos_start, "gpu_end_ns": nanos_end,
            "event_us_per_period": self.begin.elapsed_time(self.end) * 1000 / (queue * self.periods_per_graph),
            "stamp_ns_per_period": (nanos_end - nanos_start) / self.periods_per_graph,
            "stamp_cycles_per_period": (cycle_end - cycle_start) / self.periods_per_graph
            if sm_start == sm_end and cycle_end > cycle_start else None,
            "sm_start": sm_start, "sm_end": sm_end,
        }

    def measure_operations(self):
        if self.anchor is None:
            raise ValueError("Replay does not record operation intervals")
        row = self.measure(1)
        row["operations"] = [{
            "id": f"{stream}.{index}", "start_us": 1000 * self.anchor.elapsed_time(begin),
            "time_us": 1000 * begin.elapsed_time(end),
        } for stream, index, begin, end in self.operation_events]
        return row

    def measure_for(self, *, queue, seconds, phase):
        until = time.monotonic() + seconds
        rows = []
        while time.monotonic() < until:
            rows.append({"phase": phase, **self.measure(queue)})
        return rows


def external_event():
    return torch.cuda.Event(enable_timing=True, external=True)


def write_rows(path, rows):
    with path.open("w") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
