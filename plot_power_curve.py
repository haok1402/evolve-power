"""Export the binned board-power curves as a standalone SVG."""

import argparse
from html import escape
from math import ceil, floor
from pathlib import Path

from predict import read_json


SERIES = {
    "measured": ("Measured", "#172f48", ""),
    "ops_only": ("Operator-only forecast", "#bd550b", "8 4"),
    "buffer_pattern_known": ("Buffer-aware forecast", "#00806e", "2 3"),
}


def label(x, y, value, *, size=13, anchor="start", weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(str(value))}</text>')


def line(x1, y1, x2, y2, color, *, width=1, dash=""):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')


def chart(report, filename):
    cases = [
        next(trial for trial in report["trials"].values() if trial["pattern"] == pattern)
        for pattern in ("reuse", "rotate")
    ]
    x_max = max(case["bins"][-1]["end_s"] for case in cases)
    levels = [value for case in cases for row in case["bins"]
              for value in (row["actual_w"], *row["predicted_w"].values())]
    y_min, y_max = 50 * floor(min(levels) / 50), 50 * ceil(max(levels) / 50)
    x_left, x_right, height = 83, 875, 151
    content = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="910" height="493" viewBox="0 0 910 493">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#253746">',
        label(35, 32, "One H200, identical operations and input values", size=21, weight="bold"),
        label(35, 52, "Average board power (W) in one-second bins"),
    ]
    legend_x = 83
    for name, color, dash in SERIES.values():
        content.append(line(legend_x, 74, legend_x + 25, 74, color, width=2, dash=dash))
        content.append(label(legend_x + 31, 78, name, size=12))
        legend_x += 186

    def xpos(seconds):
        return round(x_left + (x_right - x_left) * seconds / x_max, 2)

    for index, (case, top) in enumerate(zip(cases, (115, 305), strict=True)):
        bottom = top + height

        def ypos(watts):
            return round(bottom - height * (watts - y_min) / (y_max - y_min), 2)

        title = "Reuse one set of buffers" if index == 0 else "Rotate eight identical copies"
        content.append(label(x_left, top - 10, title, size=14, weight="bold"))
        for tick in range(y_min, y_max + 1, 50):
            content.append(line(x_left, ypos(tick), x_right, ypos(tick), "#e3e9ed"))
            content.append(label(x_left - 10, ypos(tick) + 4, tick, size=11, anchor="end"))
        content.append(line(x_left, top, x_left, bottom, "#adb8c0"))
        content.append(line(x_left, bottom, x_right, bottom, "#adb8c0"))
        for tick in range(0, int(x_max) + 1, 2):
            content.append(line(xpos(tick), bottom, xpos(tick), bottom + 4, "#adb8c0"))
            if index == 1:
                content.append(label(xpos(tick), bottom + 16, tick, size=11, anchor="middle"))

        for method, (_, color, dash) in SERIES.items():
            if method == "buffer_pattern_known" and index == 0:
                continue
            points = []
            for row in case["bins"]:
                power = row["actual_w"] if method == "measured" else row["predicted_w"][method]
                points.extend(f"{xpos(row[edge])},{ypos(power)}" for edge in ("start_s", "end_s"))
            data = " ".join(points)
            content.append(f'<polyline points="{data}" fill="none" stroke="{color}" '
                           f'stroke-width="2.1" stroke-dasharray="{dash}"/>')
    content.append(label(480, 485, "Elapsed time (seconds)", anchor="middle"))
    content.append("</g></svg>")
    filename.write_text("\n".join(content) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    chart(read_json(args.score), args.output)
