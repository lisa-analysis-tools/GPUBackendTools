"""Check an installed CPU wheel: import, CPU backend, one spline against SciPy.

Also checks that the wheel holds the files that the native builds of the downstream
packages read from it. Run it with the Python that has the wheel installed:

    python tools/smoke_cpu.py
"""

import os

import numpy as np
from scipy.interpolate import CubicSpline

import gpubackendtools
from gpubackendtools.interpolate import CubicSplineInterpolant

# lisaanalysistools, BBHx and GBGPU take these from gpubackendtools.get_include()
BUILD_FILES = [
    "GPUBackendToolsConfig.cmake",
    "Interpolate.cu",
    "Interpolate.hh",
    "InterpolateDevice.hh",
    "cmake_functions.cmake",
    "cuda_complex.hpp",
    "gbt_binding.hpp",
    "gbt_global.h",
]


def main():
    print(f"gpubackendtools {gpubackendtools.__version__} in {gpubackendtools.__file__}")
    assert not gpubackendtools._is_editable, "this is the source tree, not an installed wheel"

    backend = gpubackendtools.get_backend("gbt_cpu")
    assert backend.xp is np

    # Two splines on uneven grids, through the class that users call
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0.0, 10.0, size=(2, 200)), axis=1)
    y = np.stack([np.sin(x[0]), np.exp(-0.3 * x[1])])
    x_new = np.stack([np.linspace(row[0], row[-1], 1001) for row in x])
    result = CubicSplineInterpolant(x, y, force_backend="cpu")(x_new)
    expected = np.stack([CubicSpline(x[i], y[i])(x_new[i]) for i in range(2)])
    difference = np.abs(result - expected).max()
    print(f"largest difference from SciPy: {difference:.1e}")
    assert difference < 1e-10

    # An error in the native code arrives as an exception
    short = [np.zeros(2) for _ in range(4)]
    try:
        backend.fit_uniform_cubic_splines(*short, 1, 2, 0.1)
    except ValueError as error:
        print(f"native error arrives in Python: {error}")
    else:
        raise AssertionError("a spline of 2 points must be refused")

    include = gpubackendtools.get_include()
    missing = [f for f in BUILD_FILES if not os.path.isfile(os.path.join(include, f))]
    assert not missing, f"missing in {include}: {missing}"
    print("CPU wheel ok")


if __name__ == "__main__":
    main()
