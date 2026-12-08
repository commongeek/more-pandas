"""Public API and pandas value/type compatibility tests for iter_rows.

Run after building the extension: python -m unittest discover -s tests -v.
"""
from __future__ import annotations

import gc
import importlib.util
from itertools import product
import math
import unittest
import weakref

import numpy as np
import pandas as pd

from more_pandas import iter_rows


_RESERVED_FIELDS = {"n_fields", "n_sequence_fields", "n_unnamed_fields"}


class _Payload:
    """Weak-referenceable value used to verify ownership and cycle collection."""


class IterRowsTests(unittest.TestCase):
    def assert_scalar_matches(self, actual, expected):
        self.assertIs(type(actual), type(expected), (actual, expected))
        if expected is pd.NA or expected is pd.NaT or expected is None:
            self.assertIs(actual, expected)
        elif isinstance(expected, (list, dict, set, np.ndarray, _Payload)):
            # pandas iteration returns references to objects stored in cells.
            self.assertIs(actual, expected)
        elif isinstance(expected, (float, np.floating)):
            if math.isnan(expected):
                self.assertTrue(math.isnan(actual))
            else:
                self.assertEqual(actual, expected)
                if expected == 0:
                    self.assertEqual(math.copysign(1, actual), math.copysign(1, expected))
        elif isinstance(expected, (complex, np.complexfloating)):
            for a, e in ((actual.real, expected.real), (actual.imag, expected.imag)):
                if math.isnan(e):
                    self.assertTrue(math.isnan(a))
                else:
                    self.assertEqual(a, e)
        else:
            self.assertEqual(actual, expected)

    def assert_values_match(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, e in zip(actual, expected, strict=True):
            self.assert_scalar_matches(a, e)

    def assert_frame_matches(self, df):
        for index in (True, False):
            expected = list(df.itertuples(index=index))
            for view in (False, True):
                with self.subTest(index=index, view=view):
                    iterator = iter_rows(df, index=index, view=view)
                    self.assertIs(iter(iterator), iterator)
                    rows = list(iterator)
                    self.assertEqual(len(rows), len(expected))
                    self.assertEqual(len({id(row) for row in rows}), len(rows))
                    # Exhaustion must remain stable, including empty inputs.
                    for _ in range(2):
                        with self.assertRaises(StopIteration):
                            next(iterator)
                    for row, ref in zip(rows, expected, strict=True):
                        names = tuple(
                            f"_{i}" if name in _RESERVED_FIELDS else name
                            for i, name in enumerate(ref._fields)
                        )
                        self.assertEqual(row._fields, names)
                        self.assert_values_match(tuple(row), ref)
                        self.assert_values_match(row._astuple(), ref)
                        self.assert_values_match(row[:], ref)
                        self.assert_values_match(row[::-1], tuple(ref)[::-1])
                        self.assert_values_match(row[1::2], tuple(ref)[1::2])
                        self.assert_values_match(row[-2:], tuple(ref)[-2:])
                        mapping = row._asdict()
                        self.assertIsInstance(mapping, dict)
                        self.assertEqual(tuple(mapping), names)
                        for i, name in enumerate(names):
                            self.assert_scalar_matches(row[i], ref[i])
                            self.assert_scalar_matches(row[i - len(ref)], ref[i])
                            self.assert_scalar_matches(getattr(row, name), ref[i])
                            self.assert_scalar_matches(mapping[name], ref[i])

    def test_numeric_dtypes_and_scalar_types(self):
        data = {}
        for dtype in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
            limits = np.iinfo(dtype)
            data[dtype] = np.array([limits.min, 0, limits.max], dtype=dtype)
        for dtype in ("float16", "float32", "float64"):
            data[dtype] = np.array([-0.0, np.nan, np.inf], dtype=dtype)
        for dtype in ("complex64", "complex128"):
            data[dtype] = np.array([1 + 2j, complex(float("nan"), 1), -3 - 4j], dtype=dtype)
        data["flag"] = np.array([True, False, True], dtype=bool)
        self.assert_frame_matches(pd.DataFrame(data))

    def test_nullable_dtypes_and_missing_values(self):
        self.assert_frame_matches(pd.DataFrame({
            "i8": pd.array([-1, pd.NA, 2], dtype="Int8"),
            "i64": pd.array([-1, pd.NA, 2], dtype="Int64"),
            "u64": pd.array([0, pd.NA, 2**64 - 1], dtype="UInt64"),
            "f32": pd.array([1.25, pd.NA, -0.0], dtype="Float32"),
            "f64": pd.array([1.25, pd.NA, -0.0], dtype="Float64"),
            "flag": pd.array([True, pd.NA, False], dtype="boolean"),
            "text": pd.array(["zażółć", pd.NA, ""], dtype="string[python]"),
        }))

    def test_strings_objects_and_categories(self):
        self.assert_frame_matches(pd.DataFrame({
            "text": ["a", "żółć", ""],
            "object": pd.Series([[1], {"value": 2}, np.array([3, 4])], dtype=object),
            "missing_object": pd.Series([None, pd.NA, np.nan], dtype=object),
            "category": pd.Categorical(["low", None, "high"], categories=["low", "high"], ordered=True),
            "numeric_category": pd.Categorical([10, 20, 10]),
        }))

    def test_datetime_timedelta_period_interval_and_sparse(self):
        self.assert_frame_matches(pd.DataFrame({
            "datetime": pd.to_datetime(["2026-01-01", None, "2026-01-03"]),
            "milliseconds": np.array(["2026-01-01", "NaT", "2026-01-03"], dtype="datetime64[ms]"),
            "timezone": pd.date_range("2026-01-01", periods=3, tz="Europe/Warsaw"),
            "timedelta": pd.to_timedelta([1, None, 3], unit="h"),
            "period": pd.array(["2026-01", None, "2026-03"], dtype="period[M]"),
            "interval": pd.arrays.IntervalArray.from_tuples([(0, 1), None, (2, 3)]),
            "sparse": pd.arrays.SparseArray([0.0, np.nan, 2.0], fill_value=0.0),
        }))

    @unittest.skipUnless(importlib.util.find_spec("pyarrow") is not None, "pyarrow is not installed")
    def test_arrow_backed_columns(self):
        import pyarrow as pa

        self.assert_frame_matches(pd.DataFrame({
            "integer": pd.array([1, None, 3], dtype=pd.ArrowDtype(pa.int64())),
            "floating": pd.array([1.5, None, 3.5], dtype=pd.ArrowDtype(pa.float64())),
            "boolean": pd.array([True, None, False], dtype=pd.ArrowDtype(pa.bool_())),
            "text": pd.array(["a", None, "żółć"], dtype="string[pyarrow]"),
            "timestamp": pd.array(
                [pd.Timestamp("2026-01-01"), None, pd.Timestamp("2026-01-03")],
                dtype=pd.ArrowDtype(pa.timestamp("ns")),
            ),
        }))

    def test_renamed_fields_and_unicode(self):
        columns = ["dup", "dup", "1number", "with space", "_hidden", "class", "cena_żółć",
                   "Index", "n_fields", "n_sequence_fields", "n_unnamed_fields", 123]
        self.assert_frame_matches(pd.DataFrame([range(len(columns)), range(20, 20 + len(columns))], columns=columns))

    def test_multiindex_columns_and_row_indexes(self):
        columns = pd.MultiIndex.from_tuples([("price", "open"), ("price", "close"), ("volume", "sum")])
        indexes = [
            pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)], names=["symbol", "number"]),
            pd.date_range("2026-01-01", periods=3, tz="UTC"),
            pd.CategoricalIndex(["x", "y", "x"]),
            pd.period_range("2026-01", periods=3, freq="M"),
        ]
        for index in indexes:
            with self.subTest(index_type=type(index).__name__):
                self.assert_frame_matches(pd.DataFrame(np.arange(9).reshape(3, 3), columns=columns, index=index))

    def test_empty_frames_and_no_columns(self):
        for df in (pd.DataFrame(), pd.DataFrame(index=[1, 2, 3]),
                   pd.DataFrame({"value": pd.Series([], dtype="float64")})):
            with self.subTest(shape=df.shape):
                self.assert_frame_matches(df)

    def test_strided_reversed_and_row_major_buffers(self):
        df = pd.DataFrame(np.arange(40, dtype=np.float64).reshape(10, 4), columns=list("abcd"))
        for frame in (df, df.iloc[::2], df.iloc[::-1], df.iloc[::-2]):
            with self.subTest(index=list(frame.index)):
                self.assert_frame_matches(frame)

    def test_non_native_byte_order_and_unaligned_columns(self):
        for dtype in ("int32", "float64"):
            array = np.array([1, 2, 3], dtype=np.dtype(dtype).newbyteorder("S"))
            df = pd.DataFrame({"value": array}, copy=False)
            self.assertFalse(df["value"].dtype.isnative)
            with self.subTest(dtype=str(array.dtype)):
                self.assert_frame_matches(df)
        storage = bytearray(3 * np.dtype("float64").itemsize + 1)
        array = np.ndarray(3, dtype="float64", buffer=storage, offset=1)
        array[:] = [1.5, 2.5, 3.5]
        df = pd.DataFrame({"value": array}, copy=False)
        self.assertFalse(df["value"].to_numpy(copy=False).flags.aligned)
        self.assert_frame_matches(df)

    def test_defaults_and_keyword_only_options(self):
        df = pd.DataFrame({"a": [1.0, 2.0]}, index=[10, 20])
        row = next(iter_rows(df))
        self.assertEqual(row._fields, ("Index", "a"))
        self.assertEqual(tuple(row), (10, 1.0))
        df.loc[10, "a"] = 99.0
        self.assertEqual(row.a, 1.0)  # view=False is the safe default
        for args in ((df, False), (df, False, False)):
            with self.assertRaises(TypeError):
                iter_rows(*args)

    def test_invalid_argument_types(self):
        for value in (None, {"a": [1]}, [[1]], pd.Series([1])):
            with self.subTest(data_type=type(value).__name__):
                with self.assertRaises(TypeError):
                    iter_rows(value)
        df = pd.DataFrame({"a": [1]})
        for option in ("index", "view"):
            for value in (None, 0, 1, "false", []):
                with self.subTest(option=option, value=value):
                    with self.assertRaises(TypeError):
                        iter_rows(df, **{option: value})

    def test_partial_iteration_and_saved_rows_do_not_alias(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        for view in (False, True):
            with self.subTest(view=view):
                iterator = iter_rows(df, view=view, index=False)
                first = next(iterator)
                second = next(iterator)
                self.assertIsNot(first, second)
                self.assertEqual((first.a, second.a), (1, 2))
                self.assertEqual([tuple(row) for row in iterator], [(3, 6)])
                self.assertEqual((first.a, second.a), (1, 2))
                del iterator
                gc.collect()
                self.assertEqual(tuple(first), (1, 4))

    def test_row_indexing_errors_and_readonly_attributes(self):
        df = pd.DataFrame({"a": [1], "b": [2]})
        for view in (False, True):
            with self.subTest(view=view):
                row = next(iter_rows(df, index=False, view=view))
                for position in (-3, 2, 10**30):
                    with self.assertRaises(IndexError):
                        row[position]
                for position in ("a", 1.25):
                    with self.assertRaises(TypeError):
                        row[position]
                self.assertEqual(row[np.int64(1)], 2)
                with self.assertRaises(ValueError):
                    row[::0]
                for name in ("a", "_i", "_fields", "arbitrary_attribute"):
                    with self.assertRaises((AttributeError, TypeError)):
                        setattr(row, name, 99)
                with self.assertRaises((AttributeError, TypeError)):
                    del row.a
                with self.assertRaises(TypeError):
                    row[0] = 99

    def test_manual_construction_cannot_create_an_uninitialized_row(self):
        for view in (False, True):
            with self.subTest(view=view):
                row = next(iter_rows(pd.DataFrame({"a": [1]}), index=False, view=view))
                cls = type(row)
                # Do not dereference a manually-created object if an invalid
                # constructor is accidentally accepted: fail safely instead.
                for construct in (lambda: cls(), lambda: cls(-1), lambda: cls.__new__(cls)):
                    with self.assertRaises((ValueError, TypeError)):
                        construct()

    def test_records_survive_source_changes_and_share_object_cells_shallowly(self):
        payload = ["original"]
        df = pd.DataFrame({"a": [1.5], "obj": [payload]}, index=["row"])
        row = next(iter_rows(df))
        df.loc["row", "a"] = 99.0
        df["obj"] = [["replacement"]]
        df.index = ["different"]
        self.assertEqual(row.Index, "row")
        self.assertEqual(row.a, 1.5)
        self.assertIs(row.obj, payload)
        payload.append("changed")
        self.assertEqual(row.obj, ["original", "changed"])

    def test_rows_own_required_values_after_source_and_iterator_are_deleted(self):
        for view in (False, True):
            with self.subTest(view=view):
                payload = _Payload()
                payload_ref = weakref.ref(payload)
                df = pd.DataFrame({"a": [1.5], "obj": [payload]})
                iterator = iter_rows(df, index=False, view=view)
                row = next(iterator)
                del payload, iterator, df
                gc.collect()
                self.assertIsNotNone(payload_ref())
                self.assertEqual(row.a, 1.5)
                self.assertIs(row.obj, payload_ref())
                self.assertEqual(row._fields, ("a", "obj"))
                del row
                gc.collect()
                self.assertIsNone(payload_ref())

    def test_cycles_through_object_cells_are_collectible(self):
        cases = product((False, True), (False, True),
                        ("object", "category", "sparse", "index", "multiindex"))
        for view, index, storage in cases:
            with self.subTest(view=view, index=index, storage=storage):
                payload = _Payload()
                payload_ref = weakref.ref(payload)
                if storage == "category":
                    df = pd.DataFrame({"obj": pd.Categorical([payload])})
                elif storage == "sparse":
                    df = pd.DataFrame({"obj": pd.arrays.SparseArray([payload])})
                elif storage == "index":
                    df = pd.DataFrame({"value": [1]}, index=pd.Index([payload]))
                elif storage == "multiindex":
                    df = pd.DataFrame({"value": [1]}, index=pd.MultiIndex.from_tuples([(payload, 1)]))
                else:
                    df = pd.DataFrame({"obj": [payload]})
                row = next(iter_rows(df, view=view, index=index))
                # The column/index has not been read before forming a cycle.
                payload.row = row
                del payload, row, df
                gc.collect()
                self.assertIsNone(payload_ref())


if __name__ == "__main__":
    unittest.main()
