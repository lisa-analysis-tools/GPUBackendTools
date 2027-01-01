# GPUBackendTools

[![Documentation](https://img.shields.io/badge/docs-gpubackendtools-brightgreen)](https://lisa-analysis-tools.github.io/GPUBackendTools/)

`gpubackendtools` is a small package for Python code that runs on a CPU and on NVIDIA GPUs. It finds out what your
computer has, and gives your classes the matching arrays (NumPy or CuPy) and compiled functions. It also computes cubic
splines for thousands of curves at once. The LISA Analysis Tools and FastEMRIWaveforms are built on it.

```python
import numpy as np
from gpubackendtools.interpolate import CubicSplineInterpolant

x = np.linspace(0, 2 * np.pi, 50)
# x and y have one row for each curve; here there is one curve
spline = CubicSplineInterpolant(x[None, :], np.sin(x)[None, :], force_backend="cpu")
print(spline(np.array([[1.0, 2.0]]))[0], np.sin([1.0, 2.0]))
```

## The packages

`gpubackendtools` is one of a family for the analysis of data from LISA. Most people install
`lisaanalysistools` with a few extras and get the others with it.

| Package | Import | What it is for | Install it yourself? |
|---|---|---|---|
| [lisaanalysistools](https://lisa-analysis-tools.github.io/lisa-analysis-tools/) | `lisatools` | detector, noise, signals, likelihoods, global fit | **yes** |
| [gbgpu](https://lisa-analysis-tools.github.io/GBGPU/) | `gbgpu` | waveforms of galactic binaries | comes with the extra `gb` |
| [bbhx](https://lisa-analysis-tools.github.io/BBHx/) | `bbhx` | waveforms of black hole binaries | comes with the extra `mbhb` |
| [eryn](https://lisa-analysis-tools.github.io/Eryn/) | `eryn` | the sampler: tempering, changing numbers of sources | comes along. Useful on its own, also outside LISA |
| **gpubackendtools** (this one) | `gpubackendtools` | the CPU and GPU code that all of them share | comes along |
| [FastEMRIWaveforms](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms) | `few` | waveforms of extreme mass-ratio inspirals; a separate project | only for EMRIs |
| [LATW](https://github.com/lisa-analysis-tools/LATW) | | the tutorials, as notebooks | to work through them |

## Install

**For LISA data** you do not install it yourself: it comes with `lisaanalysistools`, as
[its documentation](https://lisa-analysis-tools.github.io/lisa-analysis-tools/start/install.html) shows.

**Alone,** for your own code, install it from source for now. Version 0.2, which this page describes, is not on PyPI yet;
`pip install gpubackendtools` gives you 0.1.1. Use Linux or macOS and [conda](https://conda-forge.org/download/), which
has the compilers:

```sh
conda create -n backendtools -c conda-forge --override-channels \
    python=3.12 cxx-compiler fortran-compiler cmake ninja pkgconfig
conda activate backendtools
pip install git+https://github.com/lisa-analysis-tools/GPUBackendTools.git@spline
```

This downloads and compiles the library LAPACK too, which takes some minutes. Python 3.10 or newer is needed. A GPU is
not.

**On a GPU** from NVIDIA, on Linux, the code for it is compiled when the compiler `nvcc` is there. You also need CuPy for
your version of CUDA, for example `pip install cupy-cuda12x`. Then ask for it with `force_backend="cuda12x"` or
`"cuda13x"` where the examples have `"cpu"`. If something is missing, this says what:

<!-- not run: needs a GPU -->
```python
import gpubackendtools

gpubackendtools.get_backend("gbt_cuda12x")
```

## Learn

- [Tutorial](https://github.com/lisa-analysis-tools/GPUBackendTools/blob/spline/examples/GPUBackendTools_tutorial.ipynb):
  splines, and a class of your own that runs on a CPU and on a GPU.
- [Documentation](https://lisa-analysis-tools.github.io/GPUBackendTools/): all classes and functions, and how a package
  with compiled code registers its own backends.

## Get help, and help

Questions, bugs and ideas: open an [issue](https://github.com/lisa-analysis-tools/GPUBackendTools/issues).
If you want to change something, read
[CONTRIBUTING.md](https://github.com/lisa-analysis-tools/GPUBackendTools/blob/spline/CONTRIBUTING.md). Pull requests go
to the branch `spline`.

## Cite

There is no paper about this package. Please name it with its address,
<https://github.com/lisa-analysis-tools/GPUBackendTools>, and cite the package of the family that you use it with.

## Change the code

`install.sh` puts the package next to the others, in the folder `GPUBackendTools`, and installs a link to it. A change in a
Python file is active the next time you start Python. After a change in a C++ or CUDA file, compile the package again,
in its folder:

```sh
export PIP_CONSTRAINT="path/to/LISAanalysistools/constraints/sprint.txt"
pip install --no-build-isolation -e . \
    --config-settings=cmake.define.GBT_LAPACKE_DETECT_WITH=PKGCONFIG
```

The constraint file keeps `nanobind` at one version in all packages. Further options go in the same way, each with
`--config-settings=cmake.define.NAME=VALUE`:

| Option | Meaning |
|---|---|
| `GBT_WITH_GPU` | `AUTO` (default) compiles the code for the GPU if the CUDA compiler `nvcc` is there; `ON`, `OFF`; `ONLY` leaves out the CPU |
| `GBT_CUDA_ARCH` | the kinds of GPU, default `native`: the one in this computer |
| `GBT_LAPACKE_DETECT_WITH` | how to find the library LAPACKE: `AUTO`, `PKGCONFIG`, `CMAKE`, or `DISABLE` |
| `GBT_LAPACKE_FETCH` | `ON` or `AUTO`: download and compile LAPACKE if it is not found |

The tests are in `tests/`: `python -m unittest discover`. Those for a GPU are skipped without one. The documentation is
in `docs/source/`. To build it, install `pandoc`, then:

```sh
pip install -e '.[doc]' --no-build-isolation
sphinx-build -M html docs/source docs/build --define nbsphinx_execute=never
```

## Contributors

Michael Katz, Maxime Pigou, Mathieu Dubois, and
[others](https://github.com/lisa-analysis-tools/GPUBackendTools/graphs/contributors).

## License

Apache License 2.0, see [LICENSE](https://github.com/lisa-analysis-tools/GPUBackendTools/blob/spline/LICENSE).
