"""Associate per-activity Nsight timestamps with Hopper GPC clock samples."""

import argparse
import csv
import gzip
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
from statistics import median

from predict import read_json
from summarize_trace import classify


def sqlite_connection(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def read_metric(database, name):
    return database.execute("""
        SELECT g.timestamp, g.value
        FROM GPU_METRICS g JOIN TARGET_INFO_GPU_METRICS m USING(typeId, metricId)
        WHERE m.metricName = ?
        ORDER BY g.timestamp
    """, (name,)).fetchall()


def read_clock(database):
    samples = read_metric(database, "GPC Clock Frequency [MHz]")
    if not samples:
        raise ValueError("No H200 GPC clock metrics found")
    scale = 1e6 if median(value for _, value in samples) > 100_000 else 1
    times, rates = zip(*samples)
    return times, [value / scale for value in rates]


def active_mean(times, rates, begin, end):
    covered = 0
    frequency_ns = 0
    i = max(1, bisect_right(times, begin))
    while i < len(times) and times[i - 1] < end:
        weight = max(0, min(end, times[i]) - max(begin, times[i - 1]))
        if rates[i] >= 0:
            frequency_ns += rates[i] * weight
            covered += weight
        i += 1
    return (frequency_ns / covered if covered else None, covered / (end - begin))


def graph_groups(database):
    query = """
        SELECT k.start, k.end, 'kernel', s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName = s.id
    """
    if database.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMCPY'").fetchone():
        query += """
            UNION ALL
            SELECT start,end,'copy','memcpy' FROM CUPTI_ACTIVITY_KIND_MEMCPY
        """
    entries = database.execute(query + " ORDER BY 1")
    groups = []
    active = None
    for start, end, kind, name in entries:
        if name == "stamp":
            if active is None:
                active = []
            else:
                groups.append(active)
                active = None
        elif active is not None:
            active.append((start, end, kind, name))
    if not groups:
        raise ValueError("No complete graph trace between device markers")
    return groups


def save_csv(path, fieldnames, records):
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fieldnames)
        writer.writerows(records)


def trace_case(database, capture, raw_output=None):
    times, rates = read_clock(database)
    reads = read_metric(database, "DRAM Read Bandwidth [Throughput %]")
    read_times, read_rates = zip(*reads) if reads else ((), ())
    groups = graph_groups(database)
    schedule = capture["operations"]
    measurements = defaultdict(list)
    raw_records = []
    for graph_index, group in enumerate(groups):
        if len(group) != len(schedule) * capture["periods_per_graph"]:
            raise ValueError(f"Unexpected activity count for {capture['name']}: {len(group)}")
        for index, (start, end, kind, label) in enumerate(group):
            pos = index % len(schedule)
            expected = schedule[pos]
            if classify(kind, label) != expected:
                raise ValueError(f"Expected {expected} at position {pos}, trace reported {label}")
            duration = (end - start) / 1000
            freq, coverage = active_mean(times, rates, start, end)
            dram_read_pct, _ = active_mean(read_times, read_rates, start, end)
            if raw_output:
                raw_records.append([graph_index, index // len(schedule), pos, expected, label,
                                    start, end, freq, coverage, dram_read_pct])
            if graph_index < len(groups) // 2:
                continue
            measurements[pos].append({
                "duration_us": duration, "clock_mhz": freq, "clock_coverage": coverage,
                "clock_cycles": freq * duration if freq else None, "kernel": label,
                "dram_read_pct": dram_read_pct,
            })
    if raw_output:
        tag = capture["name"]
        save_csv(raw_output / f"{tag}-activities.csv.gz",
                 ["graph", "period", "position", "op", "activity", "start_ns", "end_ns",
                  "gpc_clock_mhz", "clock_coverage", "dram_read_throughput_pct"], raw_records)
        save_csv(raw_output / f"{tag}-gpc-clock.csv.gz", ["timestamp_ns", "gpc_clock_mhz"], zip(times, rates))
        save_csv(raw_output / f"{tag}-dram-read.csv.gz", ["timestamp_ns", "read_throughput_pct"], reads)
    operations = []
    for i, op in enumerate(schedule):
        windows = measurements[i]
        clocks = [row for row in windows if row["clock_coverage"] == 1 and row["clock_mhz"]]
        dram = [row["dram_read_pct"] for row in windows if row["dram_read_pct"] is not None]
        operations.append({
            "op": op, "position": i, "activity": windows[0]["kernel"],
            "time_us": median(row["duration_us"] for row in windows),
            "clock_mhz": median(row["clock_mhz"] for row in clocks) if clocks else None,
            "clock_cycles": median(row["clock_cycles"] for row in clocks) if clocks else None,
            "windows": len(windows), "full_clock_windows": len(clocks),
            "dram_read_throughput_pct": median(dram) if dram else None,
        })
    return {
        **capture, "operations": operations,
        "capture_time_shift_pct": 100 * (capture["with_tracing_us"] / capture["without_tracing_us"] - 1),
        "median_clock_sample_interval_us": median(b - a for a, b in zip(times, times[1:])) / 1000,
    }


def select_case(database, file, captures):
    if len(captures) == 1:
        return next(iter(captures.values()))
    rows = database.execute("""
        SELECT COALESCE(n.text,s.value)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
        WHERE COALESCE(n.text,s.value) LIKE 'power-case/%'
    """).fetchall()
    names = {text.removeprefix("power-case/") for (text,) in rows}
    if len(names) != 1:
        raise ValueError(f"Expected one named NVTX capture in {file}, got {sorted(names)}")
    return captures[names.pop()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--export-reports", action="store_true")
    parser.add_argument("--raw-output", type=Path)
    args = parser.parse_args()
    if args.raw_output:
        args.raw_output.mkdir(parents=True, exist_ok=True)
    metadata = read_json(args.metadata)
    if "captures" not in metadata:
        metadata = {"captures": [{**metadata, "operations": metadata["operations"][0]}]}
    captures = {row["name"]: row for row in metadata["captures"]}
    output = {}
    for file in args.inputs:
        if args.export_reports:
            with tempfile.TemporaryDirectory(prefix="power-nsys-") as directory:
                path = Path(directory) / "activities.sqlite"
                subprocess.run(["nsys", "export", "--quiet=true", "--type=sqlite",
                                f"--output={path}", file], check=True)
                with sqlite_connection(path) as database:
                    capture = select_case(database, file, captures)
                    output[capture["name"]] = trace_case(database, capture, args.raw_output)
        else:
            with sqlite_connection(file) as database:
                capture = select_case(database, file, captures)
                output[capture["name"]] = trace_case(database, capture, args.raw_output)
    if set(output) != set(captures):
        parser.error(f"Missing capture reports for {sorted(set(captures) - set(output))}")
    print(json.dumps({"source": str(args.metadata), "cases": output}, indent=2))


if __name__ == "__main__":
    main()
