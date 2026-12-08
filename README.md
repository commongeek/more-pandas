# more-pandas

Fast Cython-powered utilities for `pandas`.

## Requirements

- CPython 3.14+
- `pandas`, `numpy`
- `Cython>=3.0` and a C compiler for building from source

## Quickstart

```python
from more_pandas import iter_rows

for row in iter_rows(df):                       # view=False, index=True
    print(row.close)

for row in iter_rows(df, index=False, view=True):
    print(row.close, row[0])

rows = list(iter_rows(df, view=True))           # distinct lazy view per row
```

## `iter_rows(df, *, index=True, view=False)`

| Property | `view=False` (default) | `view=True` |
|---|---|---|
| Representation | Independent CPython `PyStructSequence` record | Lazy `RowView` |
| Field reads | Materialized eagerly when creating each record | Read on demand |
| Row identity | Fixed per row | Fixed per row (not a reused cursor) |
| Data ownership | Shallow snapshot (object cells stay shared) | Retains prepared column storage |
| Access | `row.col`, `row[i]`, slices, unpacking | Same |

Both modes support `len(row)`, `tuple(row)`, `row._fields`, `row._astuple()`, and `row._asdict()`.
Field names follow `DataFrame.itertuples()` renaming rules, with three extra reserved struct-sequence names (`n_fields`, `n_sequence_fields`, `n_unnamed_fields`) renamed to `_N`.

Do not mutate the source `DataFrame` while iterating or while using views.

## Development

```powershell
# Build extension in-place (into src/more_pandas/)
python setup.py build_ext --inplace

# Or editable install (reusing installed build dependencies)
pip install --no-build-isolation -e .

# Run tests
python -m unittest discover -s tests -v
python -X dev -m unittest discover -s tests -v

# Type check
mypy src/more_pandas

# Benchmarks
python benchmarks/bench_iter_rows.py --output bench_iter_rows_results.json
```
