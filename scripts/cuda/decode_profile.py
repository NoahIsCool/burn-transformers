#!/usr/bin/env python3
"""Summarize where cached decode steps spend their time, from an nsys SQLite export.

``tests/cuda_benchmarks.rs`` (``decode_loop_for_a_profiler``) runs its measured
decode steps between two idle gaps and prints a ``PROFILE`` JSON line with the
number of steps, the length of the gaps and the loop's wall time. This script
finds the device work after the last such gap and prints one
``DECODE_PROFILE`` JSON line with, per decode step:

* the wall time between the first and the last device operation;
* the time the device was busy (the union of all kernel and copy intervals)
  and idle, the latter being time it waited for the host;
* kernel launches, copies, and the host time inside each CUDA API call;
* launches and device time by kind of operation: matrix products, the search for
  the largest logit, other reductions, and the rest (elementwise work, casts,
  slices and copies);
* every kernel name with its launches and device time, longest first;
* the launches of matrix products by the element types of their operands,
  which shows whether a half-precision step multiplies anything in F32;
* the same per kernel name and number of workgroups, which separates, for
  example, the product with the vocabulary matrix from the small ones.

Usage: ``python3 decode_profile.py TRACE.sqlite TEST.log``

Python's standard library is enough; the cluster's system interpreter (3.6)
runs it.
"""

import json
import re
import sqlite3
import sys

# A gap counts from this share of the requested length on, because the device
# finishes its last operation a little after the host starts to sleep.
GAP_SHARE = 0.8
# Entries of the list by kernel and size; the rest is short launches.
SIZES = 40
# CubeCL's name of a matrix product: element types and line sizes of its operands and its output.
PRODUCT = re.compile(r"matmul_entry_lhs_(\w+?)_lhs_size_\d+_rhs_(\w+?)_rhs_size_\d+_")


def last_gap(intervals, minimum):
    """Index of the first interval after the last idle gap of at least ``minimum``.

    ``intervals`` holds ``(start, end)`` pairs sorted by start; overlapping
    intervals of several streams are allowed. Raises when there is no gap.
    """
    index = None
    end = None
    for position, (start, stop) in enumerate(intervals):
        if end is not None and start - end >= minimum:
            index = position
        end = stop if end is None else max(end, stop)
    if index is None:
        raise ValueError("the timeline has no idle gap of the expected length")
    return index


def busy_time(intervals):
    """Length of the union of ``(start, end)`` intervals sorted by start."""
    total = 0
    current = None
    for start, stop in intervals:
        if current is None or start > current[1]:
            if current is not None:
                total += current[1] - current[0]
            current = [start, stop]
        else:
            current[1] = max(current[1], stop)
    if current is not None:
        total += current[1] - current[0]
    return total


def totals(rows):
    """Sums ``(name, duration)`` pairs into ``{name: (count, duration)}``."""
    result = {}
    for name, duration in rows:
        count, time = result.get(name, (0, 0))
        result[name] = (count + 1, time + duration)
    return result


def product_operands(table):
    """Launches of matrix products in a totals table by operand types, such as ``{"bf16 x bf16": 384}``."""
    result = {}
    for name, (count, _) in table.items():
        match = PRODUCT.match(name)
        if match:
            operands = "%s x %s" % match.groups()
            result[operands] = result.get(operands, 0) + count
    return result


def operation(name):
    """The kind of operation of a CubeCL kernel. A reduction to integers is an ``argmax`` or a sort."""
    if name.startswith("matmul_entry"):
        return "matrix products"
    if name.startswith("reduce_kernel"):
        return "largest logit" if "_out_i32_" in name else "other reductions"
    return "elementwise, casts and copies"


def table_exists(connection, name):
    """Whether the export contains a table; nsys omits empty ones."""
    query = "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?"
    return connection.execute(query, (name,)).fetchone()[0] > 0


def summarize(connection, steps, gap_seconds):
    """Builds the per-step summary of the operations after the last gap (times in microseconds)."""
    kernels = connection.execute(
        "SELECT k.start, k.end, s.value, k.gridX * k.gridY * k.gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON s.id = k.shortName"
    ).fetchall()
    copies = []
    if table_exists(connection, "CUPTI_ACTIVITY_KIND_MEMCPY"):
        copies = connection.execute("SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
    intervals = sorted([row[:2] for row in kernels] + [row[:2] for row in copies])
    first = last_gap(intervals, gap_seconds * GAP_SHARE * 1e9)
    region = intervals[first:]
    begin = region[0][0]
    end = max(stop for _, stop in region)
    busy = busy_time(region)
    scale = 1e3 * steps  # nanoseconds over all steps to microseconds per step
    inside = [(name, stop - start) for start, stop, name, _ in kernels if start >= begin]
    sized = [((name, groups), stop - start) for start, stop, name, groups in kernels if start >= begin]
    moved = [size for start, _, size in copies if start >= begin]
    calls = connection.execute(
        "SELECT s.value, r.end - r.start FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
        "JOIN StringIds s ON s.id = r.nameId WHERE r.start >= "
        "(SELECT MIN(q.start) FROM CUPTI_ACTIVITY_KIND_RUNTIME q JOIN CUPTI_ACTIVITY_KIND_KERNEL k "
        "ON k.correlationId = q.correlationId WHERE k.start >= ?) AND r.start < ?",
        (begin, end),
    ).fetchall()

    def ranked(table, unit):
        """Per-step entries of a totals table, longest first."""
        return [
            {"name": name, unit: count / steps, "microseconds": time / scale}
            for name, (count, time) in sorted(table.items(), key=lambda item: -item[1][1])
        ]

    sizes = [
        {"name": name, "workgroups": groups, "launches": count / steps, "microseconds": time / scale}
        for (name, groups), (count, time) in sorted(totals(sized).items(), key=lambda item: -item[1][1])
    ]
    products = product_operands(totals(inside))
    return {
        "decode_steps": steps,
        "wall_microseconds": (end - begin) / scale,
        "device_busy_microseconds": busy / scale,
        "device_idle_microseconds": (end - begin - busy) / scale,
        "kernel_launches": len(inside) / steps,
        "copies": len(moved) / steps,
        "copied_bytes": sum(moved) / steps,
        "matmul_launches_by_operands": {operands: count / steps for operands, count in sorted(products.items())},
        "operations": ranked(totals((operation(name), duration) for name, duration in inside), "launches"),
        "kernels": ranked(totals(inside), "launches"),
        "kernels_by_size": sizes[:SIZES],
        "host_api_calls": ranked(totals(calls), "calls"),
    }


def loop_report(lines):
    """The JSON object of the only ``PROFILE`` report in a test log.

    The report may follow text on its line: the test harness prints
    ``test <name> ... `` without a line break before the test's first output.
    """
    marker = "PROFILE {"
    reports = [line[line.index(marker) + len(marker) - 1 :] for line in lines if marker in line]
    if len(reports) != 1:
        raise ValueError("the test log must hold exactly one PROFILE report, not %d" % len(reports))
    return json.loads(reports[0])


def main(arguments):
    """Reads the export and the test log, and prints the summary."""
    trace, log = arguments
    with open(log, encoding="utf-8") as handle:
        loop = loop_report(handle)
    connection = sqlite3.connect(trace)
    report = summarize(connection, loop["decode_steps"], loop["gap_seconds"])
    report["checkpoint"] = loop["checkpoint"]
    report["dtype"] = loop["dtype"]
    report["loop_microseconds"] = loop["loop_seconds"] / loop["decode_steps"] * 1e6
    print("DECODE_PROFILE " + json.dumps(report))
    print(
        "%s %s: %.0f us per step on the host clock; device busy %.0f us, idle %.0f us; %.1f launches"
        % (
            report["checkpoint"],
            report["dtype"],
            report["loop_microseconds"],
            report["device_busy_microseconds"],
            report["device_idle_microseconds"],
            report["kernel_launches"],
        )
    )
    for operands, launches in report["matmul_launches_by_operands"].items():
        print("  matrix products %-15s %38.1f launches" % (operands, launches))
    for entry in report["operations"]:
        print("  operation %-57s %7.1f launches %9.1f us" % (entry["name"], entry["launches"], entry["microseconds"]))
    for entry in report["kernels"][:25]:
        print("  kernel %-60s %7.1f launches %9.1f us" % (entry["name"][:60], entry["launches"], entry["microseconds"]))
    for entry in report["kernels_by_size"][:20]:
        print(
            "  size   %-60s %7d groups %7.1f launches %9.1f us"
            % (entry["name"][:60], entry["workgroups"], entry["launches"], entry["microseconds"])
        )
    for entry in report["host_api_calls"][:12]:
        print("  api    %-60s %7.1f calls    %9.1f us" % (entry["name"][:60], entry["calls"], entry["microseconds"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
