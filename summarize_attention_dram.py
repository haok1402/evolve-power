"""Compare DRAM read samples fully inside attention activity intervals."""

import argparse
from bisect import bisect_left, bisect_right
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median


def attention_reads(path, name):
    with gzip.open(path / f"{name}-dram-read.csv.gz", "rt") as monitor:
        rows = list(csv.DictReader(monitor))
    times = [int(row["timestamp_ns"]) for row in rows]
    rates = [float(row["read_throughput_pct"]) for row in rows]
    with gzip.open(path / f"{name}-activities.csv.gz", "rt") as trace:
        calls = [row for row in csv.DictReader(trace) if row["op"] == "attention"]
    graphs = sorted({int(row["graph"]) for row in calls})
    first_late_graph = graphs[len(graphs) // 2]
    estimates = []
    for row in calls:
        if int(row["graph"]) < first_late_graph:
            continue
        lo = bisect_left(times, int(row["start_ns"])) + 1
        hi = bisect_right(times, int(row["end_ns"]))
        if lo < hi:
            estimates.append(mean(rates[lo:hi]))
    return {"median_dram_read_throughput_pct": median(estimates), "attention_activities": len(estimates)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("activities", type=Path)
    args = parser.parse_args()
    print(json.dumps({
        name: attention_reads(args.activities, name) for name in ("attention", "dense_mix", "light_mix")
    }, indent=2))
