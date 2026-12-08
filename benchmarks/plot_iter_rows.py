"""Plot the saved benchmark (optional dependency: matplotlib).

Usage: python benchmarks/plot_iter_rows.py [bench_iter_rows_results.json] [iter_rows_benchmark.png]
"""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "bench_iter_rows_results.json")
    target = Path(sys.argv[2] if len(sys.argv) > 2 else "iter_rows_benchmark.png")
    report = json.loads(source.read_text(encoding="utf-8"))
    styles = {
        "pandas": ("pandas itertuples", "#6b7280", "o"),
        "iter_rows(view=False)": ("record (view=False)", "#2563eb", "s"),
        "iter_rows(view=True)": ("view=True", "#d97706", "^"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey="row")
    for row, frame in enumerate(("ohlcv", "wide")):
        for col, index in enumerate((True, False)):
            ax = axes[row, col]
            cases = sorted(
                (case for case in report["cases"] if case["frame"] == frame
                 and case["index"] == index and not case["read_index_minute"]),
                key=lambda case: len(case["read_columns"]),
            )
            if not cases:
                ax.set_visible(False)
                continue
            counts = [len(case["read_columns"]) for case in cases]
            for variant, (label, color, marker) in styles.items():
                times = [next(result["median_ms"] for result in case["results"]
                              if result["variant"] == variant) for case in cases]
                ax.plot(counts, times, label=label, color=color, marker=marker, linewidth=2)
            ax.set_title(f"{cases[0]['frame_columns']} columns, index={index}")
            ax.set_xticks(counts)
            ax.set_xlabel("Number of attributes read")
            ax.set_ylabel("Time [ms]")
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.94), frameon=False)
    metadata = report["metadata"]
    fig.suptitle("Iteration time vs. number of attributes read", fontsize=16, y=0.99)
    fig.text(0.5, 0.035,
             f"{metadata['rows']:,} rows · median of {metadata['repeats']} runs · setup included\n"
             "DatetimeIndex; index values are not read in these plots.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.085, 1, 0.9))
    fig.savefig(target, dpi=160, facecolor="white")
    plt.close(fig)
    print(target.resolve())


if __name__ == "__main__":
    main()
