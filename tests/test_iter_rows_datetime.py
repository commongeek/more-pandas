"""Datetime scalar parity and lifetime tests for records and lazy row views.

Run with ``python -m unittest discover -s tests -v`` after building.
"""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import unittest
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from more_pandas import iter_rows


UNITS = ("s", "ms", "us", "ns")
BLOCK_BOUNDARIES = (256, 1024, 4096)


def datetime_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    # Keep datetime both in the index and in a column, including index=False.
    return pd.DataFrame({"stamp": index.array, "value": np.arange(len(index))}, index=index)


def lifetime_frame(n: int) -> pd.DataFrame:
    # Includes the repeated local hour during the Warsaw autumn DST change.
    index = pd.date_range("2026-10-24 23:30", periods=n, freq="min", tz="UTC")
    index = index.tz_convert(ZoneInfo("Europe/Warsaw")).as_unit("us")
    return datetime_frame(index.rename("event_time"))


class IterRowsDatetimeTests(unittest.TestCase):
    def assert_timestamp_matches(self, actual, expected):
        self.assertIs(type(actual), type(expected), (actual, expected))
        if expected is pd.NaT:
            self.assertIs(actual, pd.NaT)
            return
        self.assertIsInstance(actual, pd.Timestamp)
        self.assertEqual(actual, expected)
        self.assertEqual(actual.unit, expected.unit)
        # .value would overflow for dates outside the nanosecond range.
        self.assertEqual(actual.asm8.dtype, expected.asm8.dtype)
        self.assertEqual(actual.asm8.view("i8"), expected.asm8.view("i8"))
        self.assertIs(type(actual.tz), type(expected.tz))
        self.assertEqual(actual.tz, expected.tz)
        self.assertEqual(actual.utcoffset(), expected.utcoffset())
        self.assertEqual(actual.fold, expected.fold)
        self.assertEqual(actual.isoformat(), expected.isoformat())

    def assert_frame_matches(self, df):
        original_index = df.index.copy(deep=True)
        original_freq = df.index.freq
        original_unit = df.index.unit
        original_dtype = df["stamp"].dtype
        for index in (True, False):
            expected = list(df.itertuples(index=index))
            for view in (False, True):
                with self.subTest(index=index, view=view):
                    # In view mode, first access occurs after iteration ended.
                    rows = list(iter_rows(df, index=index, view=view))
                    self.assertEqual(len(rows), len(expected))
                    for row, ref in zip(rows, expected, strict=True):
                        self.assertEqual(row._fields, ref._fields)
                        if index:
                            self.assert_timestamp_matches(row.Index, ref.Index)
                            self.assert_timestamp_matches(row[0], ref.Index)
                        self.assert_timestamp_matches(row.stamp, ref.stamp)
                        self.assert_timestamp_matches(row[int(index)], ref.stamp)
                        self.assertEqual(row.value, ref.value)
        # Boxing and slicing must not change the source index metadata.
        pd.testing.assert_index_equal(df.index, original_index, exact=True)
        self.assertEqual(df.index.freq, original_freq)
        self.assertEqual(df.index.unit, original_unit)
        self.assertEqual(df["stamp"].dtype, original_dtype)

    def test_units_missing_values_and_timezones(self):
        values = [
            "1969-12-31T23:59:59.123456789", "1970-01-01T00:00:00",
            "2026-12-08T12:34:56.987654321", "NaT",
        ]
        for unit in UNITS:
            naive = pd.DatetimeIndex(np.array(values, dtype=f"datetime64[{unit}]"))
            naive = naive.as_unit(unit).rename("event_time")
            for tz in (None, "UTC", timezone.utc, "Europe/Warsaw"):
                with self.subTest(unit=unit, tz=str(tz)):
                    index = naive if tz is None else naive.tz_localize("UTC").tz_convert(tz)
                    self.assertEqual(index.unit, unit)
                    self.assert_frame_matches(datetime_frame(index))

    def test_zoneinfo_dst_fold_preserved_for_every_unit(self):
        tz = ZoneInfo("Europe/Warsaw")
        values = [
            datetime(2026, 10, 25, 2, 30, tzinfo=tz, fold=0),
            datetime(2026, 10, 25, 2, 30, tzinfo=tz, fold=1),
            pd.NaT,
        ]
        for unit in UNITS:
            with self.subTest(unit=unit):
                index = pd.DatetimeIndex(values, name="repeated_hour").as_unit(unit)
                self.assertEqual([stamp.fold for stamp in index[:2]], [0, 1])
                self.assertNotEqual(index[0].utcoffset(), index[1].utcoffset())
                self.assert_frame_matches(datetime_frame(index))

    def test_zoneinfo_spring_transition_and_frequency(self):
        for unit in UNITS:
            with self.subTest(unit=unit):
                index = pd.date_range("2026-03-29 00:00", periods=8, freq="30min", tz="UTC")
                index = index.tz_convert(ZoneInfo("Europe/Warsaw")).as_unit(unit)
                self.assertIsNotNone(index.freq)
                self.assert_frame_matches(datetime_frame(index.rename("spring_transition")))

    def test_pre_epoch_and_dates_outside_nanosecond_range(self):
        values = ["1200-01-01", "1600-12-31", "1960-06-15", "2263-01-01", "3000-01-01", "NaT"]
        for unit in ("s", "ms", "us"):
            with self.subTest(unit=unit):
                try:
                    index = pd.DatetimeIndex(np.array(values, dtype=f"datetime64[{unit}]"))
                    index = index.as_unit(unit)
                except (pd.errors.OutOfBoundsDatetime, ValueError) as exc:
                    self.skipTest(f"pandas cannot represent these dates at {unit} resolution: {exc}")
                self.assert_frame_matches(datetime_frame(index))
                self.assert_frame_matches(datetime_frame(index.tz_localize("UTC")))

    def test_nanosecond_limits_and_nat(self):
        limits = np.iinfo(np.int64)
        ticks = np.array([limits.min + 1, -1, 0, 1, limits.max, limits.min], dtype=np.int64)
        index = pd.DatetimeIndex(ticks.view("datetime64[ns]"), name="limits")
        self.assert_frame_matches(datetime_frame(index))
        self.assert_frame_matches(datetime_frame(index.tz_localize("UTC")))

    def test_empty_and_all_nat_datetime_inputs(self):
        for unit in UNITS:
            for tz in (None, "UTC", ZoneInfo("Europe/Warsaw")):
                for values in ([], ["NaT", "NaT"]):
                    with self.subTest(unit=unit, tz=str(tz), rows=len(values)):
                        index = pd.DatetimeIndex(np.array(values, dtype=f"datetime64[{unit}]"))
                        index = index.as_unit(unit).tz_localize(tz).rename("missing")
                        self.assert_frame_matches(datetime_frame(index))

    def test_strided_and_reversed_datetime_indexes_and_columns(self):
        for unit in UNITS:
            index = pd.date_range("2026-10-25 00:00", periods=37, freq="17min", tz="UTC")
            index = index.tz_convert(ZoneInfo("Europe/Warsaw")).as_unit(unit)
            df = datetime_frame(index.rename("strided"))
            for step in (2, -1, -2):
                with self.subTest(unit=unit, step=step):
                    self.assert_frame_matches(df.iloc[::step])

    def test_saved_rows_and_timestamps_survive_multiple_block_boundaries(self):
        n = 2 * max(BLOCK_BOUNDARIES) + 3
        positions = {0, 1, n - 1}
        for boundary in BLOCK_BOUNDARIES:
            for multiple in (1, 2):
                positions.update((multiple * boundary - 1, multiple * boundary, multiple * boundary + 1))
        for view in (False, True):
            with self.subTest(view=view):
                df = lifetime_frame(n)
                expected = {position: df.index[position] for position in positions}
                iterator = iter_rows(df, view=view)
                saved_rows = {}
                saved_stamps = {}
                for position, row in enumerate(iterator):
                    if position in positions:
                        saved_rows[position] = row
                        saved_stamps[position] = (row.Index, row.stamp)
                    if position in BLOCK_BOUNDARIES:
                        for saved_position, saved in saved_rows.items():
                            self.assert_timestamp_matches(saved.Index, expected[saved_position])
                            self.assert_timestamp_matches(saved.stamp, expected[saved_position])
                self.assertEqual(set(saved_rows), positions)
                self.assertEqual(len({id(row) for row in saved_rows.values()}), len(positions))
                del iterator, df, row
                gc.collect()
                # Read old rows backwards after all later blocks were consumed.
                for position in sorted(positions, reverse=True):
                    self.assert_timestamp_matches(saved_rows[position].Index, expected[position])
                    self.assert_timestamp_matches(saved_rows[position].stamp, expected[position])
                del saved_rows, saved
                gc.collect()
                # Scalars must own their values after every row owner is gone.
                for position, stamps in saved_stamps.items():
                    for stamp in stamps:
                        self.assert_timestamp_matches(stamp, expected[position])

    def test_partial_iteration_and_detached_timestamp_lifetimes(self):
        stops = (1, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097)
        for view in (False, True):
            for stop in stops:
                with self.subTest(view=view, stop=stop):
                    df = lifetime_frame(max(stops) + 2)
                    expected_first = df.index[0]
                    expected_last = df.index[stop - 1]
                    iterator = iter_rows(df, view=view)
                    first = last = next(iterator)
                    first_stamps = (first.Index, first.stamp)
                    for _ in range(1, stop):
                        last = next(iterator)
                    last_stamps = (last.Index, last.stamp)
                    del iterator, df
                    gc.collect()
                    self.assert_timestamp_matches(first.Index, expected_first)
                    self.assert_timestamp_matches(last.Index, expected_last)
                    del first, last
                    gc.collect()
                    for stamp in first_stamps:
                        self.assert_timestamp_matches(stamp, expected_first)
                    for stamp in last_stamps:
                        self.assert_timestamp_matches(stamp, expected_last)


if __name__ == "__main__":
    unittest.main()
