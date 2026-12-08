"""Fast DataFrame row iteration with records (default) or lazy views."""

from collections.abc import Iterator
from typing import Any

import pandas as pd

__all__ = ["iter_rows"]


def iter_rows(
    df: pd.DataFrame, *, index: bool = True, view: bool = False,
) -> Iterator[Any]:
    """Iterate over rows with attribute and positional access.

    ``view=False`` creates independent, immutable records containing all values.
    This is a shallow snapshot: objects stored in cells are still shared.

    ``view=True`` creates a distinct lazy view for each row. Views retain column
    storage, even after the iterator or DataFrame is deleted. Do not modify the
    source while iterating or while using views. Views are not live observers of
    DataFrame updates and do not guarantee a snapshot of source values.

    Both variants support ``row.field``, ``row[i]``, slices, ``len(row)``,
    ``tuple(row)``, ``row._fields``, ``row._astuple()`` and ``row._asdict()``.
    The index is included as the first field when ``index=True``. Names follow
    pandas.itertuples renaming rules, with three extra reserved names:
    ``n_fields``, ``n_sequence_fields`` and ``n_unnamed_fields`` become ``_N``.

    Native numeric columns use strided buffers; other types use ``list(column)``
    to preserve pandas iteration scalars. Views prepare columns on their first
    read, except object-valued dtypes (kind="O", including strings/category),
    which are copied to GC-tracked lists up front so cycles through cell objects
    can be collected. Columns whose Series owns an object-valued index are
    also prepared up front to release that hidden reference. Conversion may
    therefore materialize a whole column.
    Source mutation during either iterator's lifetime is not supported.
    """
    ...
