from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_rows(results_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(results_dir.glob("*.csv")):
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = { (k or "").strip().lower() for k in (reader.fieldnames or []) }
            if not {"impl", "n_size", "elapsed_ms"}.issubset(fields):
                print(f"Skip CSV (missing columns): {path.name}")
                continue
            for r in reader:
                row = { (k or "").strip().lower(): (v or "").strip() for k, v in r.items() }
                if not row.get("impl") or not row.get("n_size") or not row.get("elapsed_ms"):
                    continue
                rows.append({
                    "impl": row["impl"],
                    "n_size": int(float(row["n_size"])),
                    "elapsed_ms": float(row["elapsed_ms"]),
                    "rel_error": float(row.get("rel_error") or 0.0),
                    "source": path.name,
                })

    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        items = data if isinstance(data, list) else data.get("runs", [])
        if not isinstance(items, list):
            continue
        for r in items:
            if not isinstance(r, dict):
                continue
            row = { str(k).strip().lower(): v for k, v in r.items() }
            if not all(k in row for k in ("impl", "n_size", "elapsed_ms")):
                continue
            rows.append({
                "impl": str(row["impl"]).strip(),
                "n_size": int(float(row["n_size"])),
                "elapsed_ms": float(row["elapsed_ms"]),
                "rel_error": float(row.get("rel_error") or 0.0),
                "source": path.name,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Gate 3 benchmark results.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/summary_gate3.png"))
    args = parser.parse_args()

    rows = load_rows(args.results_dir)
    if not rows:
        raise SystemExit(f"Tidak ada data benchmark valid di {args.results_dir}.")

    impls = sorted({r["impl"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax_time, ax_speedup, ax_err = axes

    baseline_map = {
        r["n_size"]: r["elapsed_ms"]
        for r in rows
        if r["impl"].lower() in {"baseline", "cpu_baseline", "ref"}
    }

    for impl in impls:
        sub = sorted([r for r in rows if r["impl"] == impl], key=lambda x: x["n_size"])
        xs = [r["n_size"] for r in sub]
        times = [r["elapsed_ms"] for r in sub]
        errs = [max(r["rel_error"], 1e-16) for r in sub]

        ax_time.plot(xs, times, marker="o", label=impl)
        ax_err.plot(xs, errs, marker="o", label=impl)

        if baseline_map:
            speedups = [
                baseline_map[n] / t if n in baseline_map and t > 0 else np.nan
                for n, t in zip(xs, times)
            ]
            ax_speedup.plot(xs, speedups, marker="o", label=impl)

    ax_time.set_title("Latency vs Frame Size (N)")
    ax_time.set_xlabel("N")
    ax_time.set_ylabel("Elapsed (ms)")
    ax_time.set_xscale("log", base=2)
    ax_time.grid(True, alpha=0.3)

    ax_speedup.set_title("Speedup vs Baseline")
    ax_speedup.set_xlabel("N")
    ax_speedup.set_ylabel("Speedup (x)")
    ax_speedup.set_xscale("log", base=2)
    ax_speedup.grid(True, alpha=0.3)

    ax_err.axhline(1e-4, color="red", linestyle="--", linewidth=1.2, label="Threshold 1e-4")
    ax_err.set_title("Normalized Relative Error")
    ax_err.set_xlabel("N")
    ax_err.set_ylabel("||a - b|| / ||a||")
    ax_err.set_xscale("log", base=2)
    ax_err.set_yscale("log")
    ax_err.grid(True, alpha=0.3)

    for ax in axes:
        ax.legend(fontsize=8)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Saved plot: {args.out}")


if __name__ == "__main__":
    main()
