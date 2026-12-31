"""This module names numba types that have no short notation such as `int32[::1]`, for use in function signatures."""

# This type declares a parameter as a 1-dimensional, C-contiguous int32 array that the function can't write to.
# A parameter of this type accepts writable arrays too, while an `int32[::1]` parameter rejects a read-only array.
READONLY_INT32_ARRAY_TYPE = "Array(int32, 1, 'C', readonly=True)"
