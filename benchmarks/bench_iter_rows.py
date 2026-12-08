"""Compare named-attribute row iteration, including iterator construction.

Run the full matrix with ``python benchmarks/bench_iter_rows.py --output results.json``.
Use ``--rows 1000 --repeats 1 --no-wide --no-small`` for a quick smoke run.
The benchmark intentionally reads the same explicit attributes through the
same consumer function for all three implementations.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from typing import Any, Callable

import numpy as np
import pandas as pd


OHLCV_COLUMNS = ("close", "open", "high", "low", "volume", "ema20", "ema50", "rsi")
WIDE_COLUMNS = tuple(f"f{i}" for i in range(32))
VARIANTS = ("pandas", "iter_rows(view=False)", "iter_rows(view=True)")


@lru_cache(maxsize=None)
def make_consumer(columns: tuple[str, ...], read_index: bool) -> Callable:
    # Names come exclusively from the constants above, never from CLI input.
    terms = [f"row.{name}" for name in columns]
    if read_index:
        terms.append("row.Index.minute")
    source = (
        "def consume(rows):\n"
        "    total = 0.0\n"
        "    for row in rows:\n"
        f"        total += {' + '.join(terms)}\n"
        "    return total\n"
    )
    namespace: dict[str, Any] = {}
    exec(compile(source, "<explicit-attribute-consumer>", "exec"), namespace)
    return namespace["consume"]


def make_ohlcv(n: int, rng: np.random.Generator) -> pd.DataFrame:
    data = {name: rng.random(n) * 100 for name in OHLCV_COLUMNS}
    data["volume"] = rng.integers(1, 10_000, size=n)
    # Keep the familiar physical column order; access order is identical for
    # every implementation and starts with close in the one-column case.
    order = ("open", "high", "low", "close", "volume", "ema20", "ema50", "rsi")
    return pd.DataFrame(
        {name: data[name] for name in order},
        index=pd.date_range("2025-01-01", periods=n, freq="min"),
    )


def make_wide(n: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(
        {name: rng.random(n) * 100 for name in WIDE_COLUMNS},
        index=pd.date_range("2025-01-01", periods=n, freq="min"),
    )


def benchmark_case(
    df: pd.DataFrame,
    frame_name: str,
    columns: tuple[str, ...],
    index: bool,
    read_index: bool,
    repeats: int,
    order_rng: random.Random,
    iter_rows: Callable,
) -> dict[str, Any]:
    consumer = make_consumer(columns, read_index)
    factories = (
        lambda: df.itertuples(index=index),
        lambda: iter_rows(df, index=index, view=False),
        lambda: iter_rows(df, index=index, view=True),
    )
    expected = sum(float(df[name].sum()) for name in columns)
    if read_index:
        expected += float(np.asarray(df.index.minute).sum())

    # Validate outside the timed section, then warm each implementation once.
    checksums = []
    for label, factory in zip(VARIANTS, factories, strict=True):
        observed = consumer(factory())
        np.testing.assert_allclose(
            observed, expected, rtol=1e-10, atol=1e-7,
            err_msg=f"{frame_name}, {label}, index={index}, columns={columns}",
        )
        checksums.append(float(observed))
        consumer(factory())

    samples: list[list[float]] = [[] for _ in VARIANTS]
    orders = []
    for _ in range(repeats):
        order = list(range(len(VARIANTS)))
        order_rng.shuffle(order)
        orders.append([VARIANTS[i] for i in order])
        for variant in order:
            start = time.perf_counter_ns()
            consumer(factories[variant]())
            samples[variant].append((time.perf_counter_ns() - start) / 1_000_000)

    baseline = statistics.median(samples[0])
    results = []
    for label, times, checksum in zip(VARIANTS, samples, checksums, strict=True):
        median = statistics.median(times)
        results.append({
            "variant": label,
            "median_ms": median,
            "min_ms": min(times),
            "speedup_vs_pandas": baseline / median,
            "samples_ms": times,
            "checksum": checksum,
        })

    suffix = "+Index.minute" if read_index else ""
    print(
        f"\n{frame_name}: {len(df):,} x {len(df.columns)}, "
        f"index={index}, read={len(columns)}{suffix}",
        flush=True,
    )
    for result in results:
        print(
            f"  {result['variant']:23s} "
            f"median {result['median_ms']:9.3f} ms  "
            f"min {result['min_ms']:9.3f} ms  "
            f"speedup {result['speedup_vs_pandas']:6.2f}x",
            flush=True,
        )
    return {
        "frame": frame_name,
        "rows": len(df),
        "frame_columns": len(df.columns),
        "index_type": type(df.index).__name__,
        "index": index,
        "read_columns": list(columns),
        "read_index_minute": read_index,
        "expected_checksum": expected,
        "measurement_order": orders,
        "results": results,
    }


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=positive_int, default=250_000)
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--output", type=Path, help="write metadata and samples as JSON")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wide", action="store_true", help="skip the 32-column frame")
    parser.add_argument("--no-small", action="store_true", help="skip the 1,000-row frame")
    args = parser.parse_args()

    from more_pandas import iter_rows

    started = time.perf_counter()
    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "python_implementation": platform.python_implementation(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "cython": package_version("Cython"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "rows": args.rows,
        "repeats": args.repeats,
        "seed": args.seed,
        "include_wide": not args.no_wide,
        "include_small": not args.no_small,
        "timer": "perf_counter_ns",
        "timing_includes": "iterator setup and complete consumer loop",
        "warmup": "one validation pass plus one additional pass per variant/case",
        "interleaving": "seeded shuffle of the three variants in every repetition",
        "gc": "left enabled with interpreter defaults",
        "index_note": "index=True exposes Index; only explicit Index.minute cases read it",
    }
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    data_rng = np.random.default_rng(args.seed)
    order_rng = random.Random(args.seed)
    frame_specs = [("ohlcv", make_ohlcv, args.rows, OHLCV_COLUMNS, (1, 2, 4, 8))]
    if not args.no_wide:
        frame_specs.append(("wide", make_wide, args.rows, WIDE_COLUMNS, (1, 2, 4, 8, 16, 32)))
    if not args.no_small:
        frame_specs.append(("small", make_ohlcv, 1_000, OHLCV_COLUMNS, (1, 2, 4, 8)))

    cases = []
    for frame_name, make_frame, rows, columns, counts in frame_specs:
        df = make_frame(rows, data_rng)
        for index in (True, False):
            for count in counts:
                cases.append(benchmark_case(
                    df, frame_name, columns[:count], index, False,
                    args.repeats, order_rng, iter_rows,
                ))
        if frame_name != "wide":
            cases.append(benchmark_case(
                df, frame_name, columns[:8], True, True,
                args.repeats, order_rng, iter_rows,
            ))
        del df

    elapsed = time.perf_counter() - started
    report = {"metadata": metadata, "elapsed_seconds": elapsed, "cases": cases}
    if args.output is not None:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nJSON: {args.output.resolve()}", flush=True)
    print(f"Completed {len(cases)} cases in {elapsed:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
