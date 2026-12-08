# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
"""Fast DataFrame row iteration with records (default) or lazy views.

Build in-place with ``python setup.py build_ext --inplace`` or install in
editable mode with ``pip install --no-build-isolation -e .``.
Requires CPython 3.14+, pandas, NumPy and Cython for the build.
"""

import collections
import functools
import operator

import numpy as np
import pandas as pd
cimport cython
from cpython.buffer cimport PyObject_GetBuffer, PyBuffer_Release, PyBUF_STRIDES
from cpython.object cimport PyObject, PyTypeObject
from cpython.sequence cimport PySequence_Fast_ITEMS
from libc.limits cimport INT_MAX
from libc.stdint cimport int8_t, int16_t, int32_t, int64_t
from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport malloc, free

__all__ = ["iter_rows"]


cdef extern from "Python.h":
    ctypedef struct PyStructSequence_Field:
        const char* name
        const char* doc

    ctypedef struct PyStructSequence_Desc:
        const char* name
        const char* doc
        PyStructSequence_Field* fields
        int n_in_sequence

    PyTypeObject* PyStructSequence_NewType(PyStructSequence_Desc*) except NULL
    PyObject* PyStructSequence_New(PyTypeObject*)
    void PyStructSequence_SetItem(PyObject*, Py_ssize_t, PyObject*)
    void PyObject_GC_Track(void*)
    int PyType_Freeze(PyTypeObject*) except -1
    PyObject* raw_float "PyFloat_FromDouble"(double)
    PyObject* raw_int "PyLong_FromLongLong"(long long)
    PyObject* raw_uint "PyLong_FromUnsignedLongLong"(unsigned long long)
    void raw_incref "Py_INCREF"(PyObject*)
    void raw_decref "Py_DECREF"(PyObject*)
    PyObject* raw_true "Py_True"
    PyObject* raw_false "Py_False"


cdef enum Kind:
    UNREADY = -1
    OBJECTS = 0
    F64 = 1
    F32 = 2
    I64 = 3
    I32 = 4
    I16 = 5
    I8 = 6
    U64 = 7
    U32 = 8
    U16 = 9
    U8 = 10
    BOOL = 11


cdef struct Reader:
    int kind
    const char* data
    Py_ssize_t stride


cdef inline PyObject* _read_newref(Reader* r, Py_ssize_t i) noexcept:
    """Return a new Python reference; the caller checks allocation errors."""
    cdef const char* p = r.data + i * r.stride
    cdef PyObject* value
    if r.kind == F64:
        return raw_float((<const double*>p)[0])
    elif r.kind == F32:
        return raw_float((<const float*>p)[0])
    elif r.kind == I64:
        return raw_int((<const int64_t*>p)[0])
    elif r.kind == I32:
        return raw_int((<const int32_t*>p)[0])
    elif r.kind == I16:
        return raw_int((<const int16_t*>p)[0])
    elif r.kind == I8:
        return raw_int((<const int8_t*>p)[0])
    elif r.kind == U64:
        return raw_uint((<const uint64_t*>p)[0])
    elif r.kind == U32:
        return raw_uint((<const uint32_t*>p)[0])
    elif r.kind == U16:
        return raw_uint((<const uint16_t*>p)[0])
    elif r.kind == U8:
        return raw_uint((<const uint8_t*>p)[0])
    elif r.kind == BOOL:
        value = raw_true if (<const uint8_t*>p)[0] else raw_false
    else:
        value = (<PyObject**>p)[0]
    raw_incref(value)
    return value


cdef dict _KINDS = {
    "float64": F64, "float32": F32,
    "int64": I64, "int32": I32, "int16": I16, "int8": I8,
    "uint64": U64, "uint32": U32, "uint16": U16, "uint8": U8,
    "bool": BOOL,
}
cdef object _VIEW_TOKEN = object()
cdef tuple _VIEW_ARGS = (_VIEW_TOKEN,)
cdef class RowView


@cython.final
cdef class _Column:
    cdef object _source
    cdef object _array
    cdef list _values
    cdef Reader _reader
    cdef Py_buffer _buffer
    cdef bint _has_buffer
    cdef Py_ssize_t _n

    def __cinit__(self, source):
        self._source = source
        self._n = len(source)
        self._reader.kind = UNREADY
        self._has_buffer = False
        # Object-valued arrays (including category/custom extension storage)
        # may hide Python references from cyclic GC. Keep them in a tracked
        # list from the start, even for unaccessed views. String dtypes also
        # report kind='O' and deliberately use this conservative path.
        # A Series also owns its index. Release it early when that index can
        # hide arbitrary object references, even if index=False was requested.
        source_index = getattr(source, "index", None)
        index_dtype = getattr(source_index, "dtype", None)
        if (getattr(source.dtype, "kind", "O") == "O"
                or getattr(index_dtype, "kind", None) == "O"):
            self._prepare()

    def __dealloc__(self):
        if self._has_buffer:
            PyBuffer_Release(&self._buffer)

    cdef void _prepare(self) except *:
        if self._reader.kind != UNREADY:
            return
        cdef object dtype = self._source.dtype
        cdef object arr
        cdef int kind = UNREADY
        # Extension dtypes must use their own iterator to preserve scalar types.
        if isinstance(dtype, np.dtype) and dtype.isnative:
            kind = _KINDS.get(dtype.name, UNREADY)
        if kind != UNREADY:
            arr = self._source.to_numpy(copy=False)
            if (isinstance(arr, np.ndarray) and arr.ndim == 1
                    and len(arr) == self._n and arr.flags.aligned
                    and arr.dtype == dtype):
                self._array = arr
                PyObject_GetBuffer(arr, &self._buffer, PyBUF_STRIDES)
                self._has_buffer = True
                self._reader.data = <const char*>self._buffer.buf
                self._reader.stride = self._buffer.strides[0]
                self._reader.kind = kind
                self._source = None
                return
        # list(Series/Index), unlike .tolist(), preserves its iteration scalars.
        self._values = list(self._source)
        if len(self._values) != self._n:
            raise RuntimeError("column length changed during iteration")
        self._reader.data = <const char*>PySequence_Fast_ITEMS(self._values)
        self._reader.stride = sizeof(PyObject*)
        self._reader.kind = OBJECTS
        self._source = None

    cdef object _read(self, Py_ssize_t i):
        if i < 0 or i >= self._n:
            raise IndexError("row position out of range")
        if self._reader.kind == UNREADY:
            self._prepare()
        cdef PyObject* value = _read_newref(&self._reader, i)
        if value == NULL:
            raise MemoryError()
        cdef object result = <object>value
        raw_decref(value)
        return result

    def __get__(self, obj, objtype):
        if obj is None:
            return self
        if not isinstance(obj, RowView):
            raise TypeError("column descriptor requires a RowView")
        return self._read((<RowView>obj)._i)


cdef class RowView:
    """Read-only row position; instantiated only by the iterator."""
    cdef readonly Py_ssize_t _i

    def __cinit__(self, token=None):
        if token is not _VIEW_TOKEN:
            raise TypeError("RowView objects must be created by iter_rows")
        self._i = -1

    def __len__(self):
        return len(type(self)._fields)

    def __getitem__(self, key):
        cdef tuple columns = type(self)._columns
        cdef Py_ssize_t n = len(columns)
        if isinstance(key, slice):
            return tuple((<_Column>columns[k])._read(self._i)
                         for k in range(*key.indices(n)))
        position = operator.index(key)
        if position < 0:
            position += n
        if position < 0 or position >= n:
            raise IndexError("row index out of range")
        cdef Py_ssize_t k = position
        return (<_Column>columns[k])._read(self._i)

    def __iter__(self):
        return iter(self._astuple())

    def _astuple(self):
        cdef tuple columns = type(self)._columns
        return tuple((<_Column>column)._read(self._i) for column in columns)

    def _asdict(self):
        return dict(zip(type(self)._fields, self._astuple()))

    def __repr__(self):
        return "RowView(" + ", ".join(
            f"{name}={value!r}"
            for name, value in zip(type(self)._fields, self._astuple())
        ) + ")"


# Frozen subclasses retain descriptors safely; descriptors lazily update their
# own state rather than replacing attributes on the class.
PyType_Freeze(<PyTypeObject*>RowView)


@cython.final
cdef class _ViewIter:
    cdef type _row_cls
    cdef Py_ssize_t _i
    cdef Py_ssize_t _n

    def __cinit__(self, type row_cls, Py_ssize_t n):
        self._row_cls = row_cls
        self._n = n
        self._i = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._i >= self._n:
            raise StopIteration
        cdef RowView row = (<PyTypeObject*>self._row_cls).tp_new(
            self._row_cls, <PyObject*>_VIEW_ARGS, NULL
        )
        row._i = self._i
        self._i += 1
        return row


def _record_asdict(self):
    return dict(zip(self._fields, self))


def _record_astuple(self):
    return tuple(self)


@functools.lru_cache(maxsize=128)
def _record_type(tuple fields):
    """Cache schema only; cached classes never retain DataFrame data."""
    cdef Py_ssize_t n = len(fields)
    if n > INT_MAX:
        raise OverflowError("too many row fields")
    cdef tuple names = tuple(field.encode("utf-8") for field in fields)
    cdef bytes type_name = b"more_pandas.Record"
    cdef PyStructSequence_Field* specs = <PyStructSequence_Field*>malloc(
        (n + 1) * sizeof(PyStructSequence_Field)
    )
    if specs == NULL:
        raise MemoryError()
    cdef PyStructSequence_Desc desc
    cdef PyTypeObject* result
    cdef type row_cls
    cdef bytes encoded
    cdef Py_ssize_t k
    try:
        for k in range(n):
            encoded = names[k]
            specs[k].name = encoded
            specs[k].doc = NULL
        specs[n].name = NULL
        specs[n].doc = NULL
        desc.name = type_name
        desc.doc = NULL
        desc.fields = specs
        desc.n_in_sequence = <int>n
        result = PyStructSequence_NewType(&desc)
        row_cls = <type>result
        raw_decref(<PyObject*>result)
        # Member descriptors contain char* names, so keep their bytes alive.
        row_cls._structseq_names = (type_name, names)
        row_cls._fields = fields
        row_cls._asdict = _record_asdict
        row_cls._astuple = _record_astuple
        PyType_Freeze(<PyTypeObject*>row_cls)
        return row_cls
    finally:
        free(specs)


@cython.final
cdef class _RecordIter:
    cdef tuple _columns
    cdef type _row_cls
    cdef Reader* _readers
    cdef Py_ssize_t _width
    cdef Py_ssize_t _i
    cdef Py_ssize_t _n

    def __cinit__(self, type row_cls, tuple columns, Py_ssize_t n):
        self._readers = NULL
        self._columns = columns
        self._row_cls = row_cls
        self._n = n
        self._width = len(columns)
        self._i = 0
        self._readers = <Reader*>malloc(self._width * sizeof(Reader))
        if self._readers == NULL:
            raise MemoryError()
        cdef Py_ssize_t k
        cdef _Column column
        for k in range(self._width):
            column = columns[k]
            column._prepare()
            self._readers[k] = column._reader

    def __dealloc__(self):
        if self._readers != NULL:
            free(self._readers)

    def __iter__(self):
        return self

    def __next__(self):
        if self._i >= self._n:
            raise StopIteration
        cdef PyObject* row = PyStructSequence_New(<PyTypeObject*>self._row_cls)
        if row == NULL:
            raise MemoryError()
        cdef PyObject* value
        cdef Py_ssize_t k
        for k in range(self._width):
            value = _read_newref(&self._readers[k], self._i)
            if value == NULL:
                raw_decref(row)
                raise MemoryError()
            PyStructSequence_SetItem(row, k, value)  # steals the new reference
        PyObject_GC_Track(row)
        self._i += 1
        cdef object result = <object>row
        raw_decref(row)
        return result


def iter_rows(df, *, index=True, view=False):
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
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas.DataFrame")
    if not isinstance(index, bool) or not isinstance(view, bool):
        raise TypeError("index and view must be bool")
    raw_fields = list(df.columns)
    if index:
        raw_fields.insert(0, "Index")
    if not raw_fields or len(df) == 0:
        return iter(())
    fields = collections.namedtuple("Row", raw_fields, rename=True)._fields
    fields = tuple(
        f"_{k}" if field in {"n_fields", "n_sequence_fields", "n_unnamed_fields"}
        else field for k, field in enumerate(fields)
    )
    cols = [df.iloc[:, k] for k in range(len(df.columns))]
    if index:
        cols.insert(0, df.index)
    cdef tuple columns = tuple(_Column(col) for col in cols)
    cdef type row_cls
    if view:
        attrs = {"__slots__": (), "_fields": fields, "_columns": columns,
                 "__module__": "more_pandas.iter_rows"}
        attrs.update(zip(fields, columns))
        row_cls = type("RowView", (RowView,), attrs)
        PyType_Freeze(<PyTypeObject*>row_cls)
        return _ViewIter(row_cls, len(df))
    row_cls = _record_type(fields)
    return _RecordIter(row_cls, columns, len(df))
