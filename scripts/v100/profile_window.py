"""Measure recorded GPU activity in one torch.profiler Chrome trace window."""

import argparse
import gzip
import json
from collections import Counter


def summarize(events, device, start, end):
    spans = []
    kernels = Counter()
    for event in events:
        category = event.get("cat")
        if event.get("ph") != "X" or category not in (
            "kernel", "gpu_memcpy", "gpu_memset"
        ):
            continue
        if str(event.get("args", {}).get("device")) != device:
            continue
        left = max(start, event["ts"])
        right = min(end, event["ts"] + event["dur"])
        if right > left:
            spans.append((left, right))
            if category == "kernel":
                kernels[event["name"]] += right - left
    if not spans:
        raise ValueError("No matching GPU events. Check device, categories and window.")
    cursor = start
    gaps = []
    for left, right in sorted(spans):
        if left > cursor:
            gaps.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < end:
        gaps.append((cursor, end))
    idle = sum(b - a for a, b in gaps)
    return {
        "window_us": end - start,
        "activity_union_us": end - start - idle,
        "uncovered_us": idle,
        "uncovered_pct": 100 * idle / (end - start),
        "largest_gaps_start_end_us": sorted(
            gaps, key=lambda pair: pair[1] - pair[0], reverse=True
        )[:10],
        "kernel_sum_us": sum(kernels.values()),
        "top_kernel_sum_us": kernels.most_common(10),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("device")
    parser.add_argument("start_us", type=float)
    parser.add_argument("end_us", type=float)
    args = parser.parse_args()
    if not args.start_us < args.end_us:
        parser.error("Expected start_us < end_us")
    opener = gzip.open if args.trace.endswith(".gz") else open
    with opener(args.trace, "rt", encoding="utf-8") as f:
        data = json.load(f)
    events = data["traceEvents"] if isinstance(data, dict) else data
    result = summarize(events, args.device, args.start_us, args.end_us)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
