"""Types for the signatures of compiled functions, for which numba has no short notation."""

# A 1-dimensional, C-contiguous int32 array that the function can't write to. Such a parameter accepts writable
# arrays too, while `int32[::1]` rejects a read-only array.
READONLY_INT32_ARRAY_TYPE = "Array(int32, 1, 'C', readonly=True)"
