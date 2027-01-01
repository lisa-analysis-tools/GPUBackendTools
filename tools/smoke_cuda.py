"""Check an installed CUDA plug-in wheel on a machine without a GPU.

    python tools/smoke_cuda.py cuda12x

Needs the core wheel, the plug-in wheel and NVIDIA's libraries (from the system or from
pip). It loads the plug-in, which fails if a symbol is supplied by nothing, and checks that
a CUDA error becomes a Python exception. It does not run anything on a GPU.
"""

import ctypes
import importlib
import sys

import gpubackendtools
from gpubackendtools.gpubackendtools import Cuda12xBackend, Cuda13xBackend

LOADERS = {
    "cuda12x": Cuda12xBackend.cuda12x_dynlib_loader,
    "cuda13x": Cuda13xBackend.cuda13x_dynlib_loader,
}


class DLTensor(ctypes.Structure):
    """``DLManagedTensor`` of the DLPack standard, flattened."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.c_void_p),
        ("byte_offset", ctypes.c_uint64),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


def pretended_gpu_array(size, keep):
    """DLPack capsule of a float64 array on GPU 0 that does not exist."""
    shape = (ctypes.c_int64 * 1)(size)
    tensor = DLTensor(
        data=0x1000, device_type=2, ndim=1, code=2, bits=64, lanes=1, shape=shape
    )
    keep += [shape, tensor]
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return new_capsule(ctypes.addressof(tensor), b"dltensor", None)


def main(flavor):
    print(f"gpubackendtools {gpubackendtools.__version__} in {gpubackendtools.__file__}")
    LOADERS[flavor]()
    interp = importlib.import_module(f"gbt_backend_{flavor}.interp")
    print(f"loaded {interp.__file__}")
    for name in (
        "CubicSplineWrapGPU",
        "CubicSplineGPU",
        "interpolate_wrap",
        "fit_cubic_spline_pcr",
        "fit_uniform_cubic_splines",
    ):
        assert hasattr(interp, name), f"{name} is missing"

    if gpubackendtools.has_backend(f"gbt_{flavor}"):
        print("this machine has a GPU: run the test suite here, too")
        return

    # Without a GPU the first CUDA call fails. The process must survive that.
    keep = []
    n = 8
    for call, args in (
        ("fit_uniform_cubic_splines", (4, (1, n, 0.1))),
        ("interpolate_wrap", (6, (n, 1))),
    ):
        arrays = [pretended_gpu_array(n, keep) for _ in range(args[0])]
        try:
            getattr(interp, call)(*arrays, *args[1])
        except RuntimeError as error:
            print(f"{call}: RuntimeError: {error}")
        else:
            raise AssertionError(f"{call} must fail without a GPU")
    print(f"{flavor} wheel ok (loaded; not run on a GPU)")


if __name__ == "__main__":
    main(sys.argv[1])
