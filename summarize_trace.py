"""Join serial CUDA Graph activities to their original operation positions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median

from predict import read_json


def classify(kind, name):
    if kind == "copy":
        return "hbm_copy"
    for pattern, operation in (
        ("nvjet", "gemm"), ("layer_norm", "norm"),
        ("flash_fwd", "attention"), ("elementwise", "elementwise"),
    ):
        if pattern in name:
            return operation
    raise ValueError(f"Unmapped activity {kind} {name}")


def trace_summary(path, prediction_path):
    metadata = read_json(path / "trace-metadata.json")
    schedule = metadata["operations"][0]
    prediction = read_json(prediction_path)[metadata["name"]]
    with sqlite3.connect(f"file:{path / 'replay.sqlite'}?mode=ro", uri=True) as database:
        entries = database.execute("""
            SELECT k.start, k.end, 'kernel', s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName = s.id
            UNION ALL
            SELECT start,end,'copy','memcpy' FROM CUPTI_ACTIVITY_KIND_MEMCPY
            UNION ALL
            SELECT start,end,'set','memset' FROM CUPTI_ACTIVITY_KIND_MEMSET
            ORDER BY 1
        """).fetchall()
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
    lengths = defaultdict(list)
    spans = defaultdict(list)
    for group in groups:
        operations = [(a, b, kind, name) for a, b, kind, name in group if kind != "set"]
        if len(operations) != metadata["periods_per_graph"] * len(schedule):
            raise ValueError("Incomplete graph activity trace")
        for index, (start, end, kind, name) in enumerate(operations):
            position = index % len(schedule)
            if classify(kind, name) != schedule[position]:
                raise ValueError(f"Trace ordering differs at operation {position}: {name}")
            previous = operations[index - 1][1] if index else start
            lengths[position].append((end - start) / 1000)
            spans[position].append((end - min(start, previous)) / 1000)
    results = []
    for index, operation in enumerate(schedule):
        trace_us = median(lengths[index])
        predicted = prediction["operations"][index]["time_us"]
        results.append({
            "id": f"0.{index}", "op": operation, "predicted_us": predicted,
            "activity_us": trace_us, "since_previous_activity_us": median(spans[index]),
            "activity_error_pct": 100 * (predicted / trace_us - 1),
            "activity_samples": len(lengths[index]),
        })
    return {
        **metadata,
        "period_change_with_tracing_pct": 100 * (metadata["with_tracing_us"] / metadata["without_tracing_us"] - 1),
        "operations": results,
        "scope": "CUDA activity timing; API bundles include auxiliary launches and dispatch gaps",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(trace_summary(args.trace, args.predictions), indent=2))
