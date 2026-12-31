"""Zero-dependency official Apache Arrow C Data Interface ctypes bindings."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from typing import Iterator, Tuple

ARROW_RELEASE_SCHEMA_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
ARROW_RELEASE_ARRAY_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class ArrowSchema(ctypes.Structure):
    """Official Apache Arrow C Data Interface ArrowSchema struct."""


ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
    ("dictionary", ctypes.POINTER(ArrowSchema)),
    ("release", ARROW_RELEASE_SCHEMA_FN),
    ("private_data", ctypes.c_void_p),
]


class ArrowArray(ctypes.Structure):
    """Official Apache Arrow C Data Interface ArrowArray struct."""


ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
    ("dictionary", ctypes.POINTER(ArrowArray)),
    ("release", ARROW_RELEASE_ARRAY_FN),
    ("private_data", ctypes.c_void_p),
]


def is_pyarrow_array(obj: object) -> bool:
    """Detect PyArrow Array without requiring pyarrow as a hard import."""
    return hasattr(obj, "_export_to_c") and callable(getattr(obj, "_export_to_c"))


def _release_schema(sch: ArrowSchema) -> None:
    if bool(sch.release):
        sch.release(ctypes.byref(sch))


def _release_array(arr: ArrowArray) -> None:
    if bool(arr.release):
        arr.release(ctypes.byref(arr))


@contextmanager
def export_arrow_c(obj: object, expected_fmt: str) -> Iterator[Tuple[ArrowArray, ArrowSchema]]:
    """Zero-copy export of a PyArrow Array via _export_to_c with strict cleanup."""
    arr = ArrowArray()
    sch = ArrowSchema()
    try:
        obj._export_to_c(ctypes.addressof(arr), ctypes.addressof(sch))  # type: ignore[attr-defined]
        fmt = sch.format.decode("ascii") if sch.format else ""
        if fmt != expected_fmt:
            raise TypeError(
                f"Expected Arrow format {expected_fmt!r}, got {fmt!r}"
            )
        if arr.null_count != 0:
            raise ValueError(
                f"Arrow array contains {arr.null_count} null(s); nulls are not supported"
            )
        if arr.offset != 0:
            raise ValueError(
                f"Arrow array has non-zero offset ({arr.offset}); pass a zero-offset slice"
            )
        if arr.n_buffers < 2 or not bool(arr.buffers):
            raise ValueError("Arrow array is missing required primitive data buffer")
        if arr.length < 0:
            raise ValueError(f"Invalid negative Arrow array length: {arr.length}")
        yield arr, sch
    finally:
        _release_array(arr)
        _release_schema(sch)
