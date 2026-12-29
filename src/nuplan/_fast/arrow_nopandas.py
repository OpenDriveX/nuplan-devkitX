"""Zero-pandas PyArrow array builders via ``Array.from_buffers``.

PyArrow's ``pa.array(...)`` unconditionally imports ``pandas`` on its first call inside
libarrow's ``InitPandasStaticData``, adding ~300ms import + ~180ms process-exit overhead even
for pure NumPy / Python inputs. Building Arrow arrays directly via ``pa.Array.from_buffers``
avoids importing ``pandas`` entirely while producing bit-identical Arrow buffers and Parquet
schemas.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import numpy as np


def pa_f64_from_numpy(pa: Any, vals: Any, *, nan_as_null: bool = True) -> Any:
    """Build a ``float64`` Arrow array without triggering PyArrow's internal ``import pandas``."""
    arr = np.ascontiguousarray(vals, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return pa.Array.from_buffers(pa.float64(), 0, [None, pa.py_buffer(arr)], null_count=0)
    if nan_as_null:
        isnan = np.isnan(arr)
        if bool(isnan.any()):
            valid = np.packbits(~isnan, bitorder="little")
            return pa.Array.from_buffers(
                pa.float64(),
                n,
                [pa.py_buffer(valid), pa.py_buffer(arr)],
                null_count=int(isnan.sum()),
            )
    return pa.Array.from_buffers(pa.float64(), n, [None, pa.py_buffer(arr)], null_count=0)


def pa_i64_from_numpy(pa: Any, vals: Any) -> Any:
    """Build an ``int64`` Arrow array from a contiguous NumPy array or integer sequence."""
    arr = np.ascontiguousarray(vals, dtype=np.int64)
    return pa.Array.from_buffers(pa.int64(), int(arr.shape[0]), [None, pa.py_buffer(arr)], null_count=0)


def pa_bool_from_seq(pa: Any, vals: Any) -> Any:
    """Build a ``bool`` Arrow array from a NumPy array or Python boolean sequence."""
    arr = np.ascontiguousarray(vals, dtype=np.bool_)
    n = int(arr.shape[0])
    bits = np.packbits(arr, bitorder="little") if n > 0 else np.empty(0, dtype=np.uint8)
    return pa.Array.from_buffers(pa.bool_(), n, [None, pa.py_buffer(bits)], null_count=0)


def pa_str_from_seq(pa: Any, vals: Sequence[Optional[str]], str_pa_type: Any) -> Any:
    """Build a ``string`` or ``large_string`` Arrow array with optional nulls."""
    n = len(vals)
    is_large = str_pa_type == pa.large_string()
    off_dtype = np.int64 if is_large else np.int32
    offsets = np.empty(n + 1, dtype=off_dtype)
    offsets[0] = 0
    if n == 0:
        return pa.Array.from_buffers(
            str_pa_type, 0, [None, pa.py_buffer(offsets), pa.py_buffer(b"")], null_count=0
        )
    chunks: list[bytes] = []
    append = chunks.append
    valid: Optional[np.ndarray] = None
    pos = 0
    for i, v in enumerate(vals):
        if v is None:
            if valid is None:
                valid = np.ones(n, dtype=np.bool_)
            valid[i] = False
        else:
            b = v.encode("utf-8") if type(v) is str else str(v).encode("utf-8")
            append(b)
            pos += len(b)
        offsets[i + 1] = pos
    data_buf = pa.py_buffer(b"".join(chunks))
    off_buf = pa.py_buffer(offsets)
    if valid is not None:
        vbits = np.packbits(valid, bitorder="little")
        return pa.Array.from_buffers(
            str_pa_type,
            n,
            [pa.py_buffer(vbits), off_buf, data_buf],
            null_count=int(n - int(valid.sum())),
        )
    return pa.Array.from_buffers(str_pa_type, n, [None, off_buf, data_buf], null_count=0)


def pa_const_str(pa: Any, str_pa_type: Any, val: Optional[str], n: int) -> Any:
    """Build a constant string (or all-null) Arrow array in O(n) without per-element encoding."""
    if val is None:
        return pa.nulls(n, type=str_pa_type)
    is_large = str_pa_type == pa.large_string()
    off_dtype = np.int64 if is_large else np.int32
    b = val.encode("utf-8")
    blen = len(b)
    if blen == 0 or n == 0:
        offsets = np.zeros(n + 1, dtype=off_dtype)
        data_bytes = b""
    else:
        offsets = np.arange(0, (n + 1) * blen, blen, dtype=off_dtype)
        data_bytes = b * n
    return pa.Array.from_buffers(
        str_pa_type, n, [None, pa.py_buffer(offsets), pa.py_buffer(data_bytes)], null_count=0
    )


def pa_masked_str(pa: Any, str_pa_type: Any, val: str, present: np.ndarray) -> Any:
    """Build a constant string array masked by boolean ``present`` array."""
    pres = np.ascontiguousarray(present, dtype=np.bool_)
    n = int(pres.shape[0])
    if n == 0 or bool(pres.all()):
        return pa_const_str(pa, str_pa_type, val, n)
    is_large = str_pa_type == pa.large_string()
    off_dtype = np.int64 if is_large else np.int32
    b = val.encode("utf-8")
    blen = len(b)
    n_pres = int(pres.sum())
    offsets = np.empty(n + 1, dtype=off_dtype)
    offsets[0] = 0
    np.cumsum(pres.astype(off_dtype, copy=False) * blen, out=offsets[1:])
    vbits = np.packbits(pres, bitorder="little")
    return pa.Array.from_buffers(
        str_pa_type,
        n,
        [pa.py_buffer(vbits), pa.py_buffer(offsets), pa.py_buffer(b * n_pres)],
        null_count=n - n_pres,
    )


def pa_list_from_packed(pa: Any, packed: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]) -> Any:
    """Build a ``list<int64|float64>`` Arrow array from C++-packed ``(offsets_i32, flat_vals, null_mask)``."""
    offsets, flat_vals, null_mask = packed
    off = np.ascontiguousarray(offsets, dtype=np.int32)
    n = int(off.shape[0]) - 1
    if flat_vals.dtype == np.int64:
        val_pa = pa_i64_from_numpy(pa, flat_vals)
    elif flat_vals.dtype == np.float64:
        val_pa = pa_f64_from_numpy(pa, flat_vals, nan_as_null=False)
    elif flat_vals.dtype == np.int32:
        fv = np.ascontiguousarray(flat_vals, dtype=np.int32)
        val_pa = pa.Array.from_buffers(pa.int32(), int(fv.shape[0]), [None, pa.py_buffer(fv)], null_count=0)
    else:
        fv = np.ascontiguousarray(flat_vals, dtype=np.float64)
        val_pa = pa.Array.from_buffers(pa.float64(), int(fv.shape[0]), [None, pa.py_buffer(fv)], null_count=0)

    list_type = pa.list_(val_pa.type)
    if null_mask is not None:
        mask_b = np.ascontiguousarray(null_mask, dtype=np.bool_)
        if bool(mask_b.any()):
            vbits = np.packbits(~mask_b, bitorder="little")
            return pa.Array.from_buffers(
                list_type,
                n,
                [pa.py_buffer(vbits), pa.py_buffer(off)],
                null_count=int(mask_b.sum()),
                children=[val_pa],
            )
    return pa.Array.from_buffers(
        list_type,
        n,
        [None, pa.py_buffer(off)],
        null_count=0,
        children=[val_pa],
    )


def pa_any_col_from_seq(pa: Any, vals: Sequence[Any], str_pa_type: Any) -> Any:
    """Build a scalar Arrow column from a homogeneous Python sequence without calling ``pa.array``."""
    n = len(vals)
    if n == 0:
        return pa.nulls(0, type=pa.null())
    if isinstance(vals, np.ndarray):
        if vals.dtype == np.float64:
            return pa_f64_from_numpy(pa, vals)
        if vals.dtype == np.int64:
            return pa_i64_from_numpy(pa, vals)
        if vals.dtype == np.bool_:
            return pa_bool_from_seq(pa, vals)

    seen_types: set[type] = set()
    has_null = False
    for v in vals:
        if v is None:
            has_null = True
        else:
            seen_types.add(type(v))

    if not seen_types:
        return pa.nulls(n, type=pa.null())
    if seen_types == {bool}:
        if not has_null:
            return pa_bool_from_seq(pa, vals)
        valid = np.array([v is not None for v in vals], dtype=np.bool_)
        arr = np.array([bool(v) if v is not None else False for v in vals], dtype=np.bool_)
        return pa.Array.from_buffers(
            pa.bool_(),
            n,
            [pa.py_buffer(np.packbits(valid, bitorder="little")), pa.py_buffer(np.packbits(arr, bitorder="little"))],
            null_count=int(n - int(valid.sum())),
        )
    if seen_types.issubset({int, np.int64, np.int32, np.int16, np.int8}):
        if not has_null:
            return pa_i64_from_numpy(pa, vals)
        return pa.array(vals, type=pa.int64())
    if seen_types.issubset({float, int, np.float64, np.float32, np.int64, np.int32}):
        fvals = [np.nan if v is None else float(v) for v in vals]
        return pa_f64_from_numpy(pa, fvals, nan_as_null=True)
    if seen_types == {str}:
        return pa_str_from_seq(pa, vals, str_pa_type)
    # Fallback for unusual nested/custom types (rare)
    return pa.array(vals)
