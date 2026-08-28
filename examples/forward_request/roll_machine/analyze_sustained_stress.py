from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[idx]


def load(path: str) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze sustained forward_request JSONL logs.")
    parser.add_argument("jsonl")
    parser.add_argument("--report-md", default="")
    args = parser.parse_args()

    rows = load(args.jsonl)
    waves = [r for r in rows if r.get("event") == "wave_summary"]
    run = next((r for r in reversed(rows) if r.get("event") == "run_summary"), {})
    latencies = [float(w.get("latency_avg_s", 0)) for w in waves]
    p95s = [float(w.get("latency_p95_s", 0)) for w in waves]
    p99s = [float(w.get("latency_p99_s", 0)) for w in waves]
    failed = sum(int(w.get("failed", 0)) for w in waves)
    success = sum(int(w.get("success", 0)) for w in waves)
    requests = sum(int(w.get("requests", 0)) for w in waves)
    error_types: Counter[str] = Counter()
    worst = sorted(waves, key=lambda x: float(x.get("latency_p99_s", 0)), reverse=True)[:10]
    for w in waves:
        for item in w.get("first_failures") or []:
            err = str(item.get("error") or "")
            error_types[err.split(":", 1)[0] or "unknown"] += 1

    lines = [
        "# sustained forward_request 压测分析",
        "",
        f"- JSONL: `{args.jsonl}`",
        f"- waves: `{len(waves)}`",
        f"- requests: `{requests}`",
        f"- success: `{success}`",
        f"- failed: `{failed}`",
        f"- success_rate: `{(success / requests * 100):.3f}%`" if requests else "- success_rate: `0%`",
        f"- run_elapsed_s: `{run.get('elapsed_s', 'unknown')}`",
        f"- run_throughput_req_s: `{run.get('throughput_req_s', 'unknown')}`",
        f"- wave_latency_avg_mean_s: `{statistics.mean(latencies):.3f}`" if latencies else "- wave_latency_avg_mean_s: `0`",
        f"- wave_latency_p95_max_s: `{max(p95s):.3f}`" if p95s else "- wave_latency_p95_max_s: `0`",
        f"- wave_latency_p99_max_s: `{max(p99s):.3f}`" if p99s else "- wave_latency_p99_max_s: `0`",
        f"- wave_latency_p99_p50_s: `{pct(p99s, 50):.3f}`" if p99s else "- wave_latency_p99_p50_s: `0`",
        "",
        "## 失败类型",
        "",
    ]
    if error_types:
        for k, v in error_types.most_common():
            lines.append(f"- `{k}`: `{v}`")
    else:
        lines.append("- 未在 wave first_failures 中记录失败。")
    lines.extend(["", "## P99 最差的 10 个 wave", ""])
    for w in worst:
        lines.append(
            "- "
            + json.dumps(
                {
                    "wave": w.get("wave"),
                    "concurrency": w.get("concurrency"),
                    "requests": w.get("requests"),
                    "success": w.get("success"),
                    "failed": w.get("failed"),
                    "elapsed_s": w.get("elapsed_s"),
                    "latency_p95_s": w.get("latency_p95_s"),
                    "latency_p99_s": w.get("latency_p99_s"),
                },
                ensure_ascii=False,
            )
        )
    text = "\n".join(lines) + "\n"
    print(text)
    if args.report_md:
        Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_md).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
