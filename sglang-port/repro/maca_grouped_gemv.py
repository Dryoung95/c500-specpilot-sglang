"""Single-stream C500 GEMV with one shared BF16 weight."""
import ctypes as c

import torch

_lib = c.CDLL("/opt/maca/lib/libmcblas.so")
_ptr, _int, _stride = c.c_void_p, c.c_int, c.c_longlong
_lib.mcblasCreate.argtypes = [c.POINTER(_ptr)]
_lib.mcblasSetStream.argtypes = [_ptr, _ptr]
_gemv = _lib.mcblasTSTgemvStridedBatched
_gemv.argtypes = [_ptr, _int, _int, _int, _ptr, _ptr, _int, _stride, _ptr,
                  _int, _stride, _ptr, _ptr, _int, _stride, _int]
_handle = _ptr()
_alpha, _beta = c.c_float(1), c.c_float(0)


def _check(status):
    if status:
        raise RuntimeError(f"mcBLAS grouped GEMV failed with status {status}")


def grouped_gemv(x, weight):
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.is_contiguous() and weight.is_contiguous()
    rows, width = x.shape
    columns = weight.shape[0]
    assert weight.shape[1] == width
    if not _handle:
        _check(_lib.mcblasCreate(c.byref(_handle)))
        print("C500 first projection using grouped GEMV", flush=True)
    _check(_lib.mcblasSetStream(_handle, torch.cuda.current_stream().cuda_stream))
    result = x.new_empty((rows, columns))
    _check(_gemv(_handle, 1, width, columns, c.byref(_alpha), weight.data_ptr(),
                 width, 0, x.data_ptr(), 1, width, c.byref(_beta),
                 result.data_ptr(), 1, columns, rows))
    return result
