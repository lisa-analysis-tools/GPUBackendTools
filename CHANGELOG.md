# Changelog

What changed for users of `gpubackendtools`, newest first. Add a line under "Unreleased" in the
pull request that makes the change. Write what a user will notice, not how it was done. The number
in brackets is the pull request or issue. The names are those of the people outside the core team
whose change it is, as on GitHub.

## Unreleased: 0.2.0

### Before you upgrade

- **Upgrade the whole family together.** The compiled modules moved from pybind11 to nanobind.
  lisaanalysistools, BBHx and GBGPU have to come from the same generation of releases.

### Added

- Cubic splines for many series at once, on the CPU, on a GPU and with JAX:
  `gpubackendtools.interpolate.CubicSplineInterpolant`, with derivatives.
- A faster spline fit for series on a uniform grid, `fit_uniform_cubic_splines`. (#6, `asasli`)
- A backend for CUDA 13. (`coen-rondeel`)
- A backend for JAX, `gbt_jax`. JAX is imported when the backend is asked for, not with the package.
  (#7)
- `BackendConsumer` is the new name of `ParallelModuleBase`. The old name still works. (#2, proposed
  by `duboism` and `mpigou`)
- The C++ and CUDA headers come with the package: `gpubackendtools.get_include()` and
  `gpubackendtools.get_cmake_module_path()`.
- Objects that hold a backend can be pickled and copied.
- `gpubackendtools.stagetimer` measures the named stages of a computation: `with stage("name"):`. One
  switch turns it on for every package of the family, with or without a wait for the GPUs. It started
  as the timer of the TDI-on-the-fly response in lisatools. (`Majoburo`)
- `Backend.synchronize()` waits until the GPUs have done their work.

### Changed

- A new README, and a tutorial that starts with the splines.
- `interpolate.py` is under the Apache licence, like the rest of the package. Its header still named the GPL.
- The error for a GPU that cannot be used has the reason in its last line, and names the package whose
  GPU code is missing. It always named `gpubackendtools-cuda12x`, also for the other packages.
- Errors about the shapes of a spline say which shape is needed.
- `has_backend("gbt_cuda")` and `has_backend("gbt_gpu")` answer, as `get_backend` does. They raised a
  `ValueError`.
- `from gpubackendtools import *` works. `__all__` named four things that were not there.
- A wrong log level raises a `ConfigurationValidationError`, not an `AttributeError`.
- A value for the option `enabled_backends` is refused with a clear error. It never had an effect.

### Removed

- `gpubackendtools.utils.citation`, `gpubackendtools.utils.citations` and
  `gpubackendtools.utils.utility`. They came from another package, and nothing used them.
- `GPUBACKENDTOOLSBackend`, `GpuBackendToolConsumer` and `globals.add_backends`, which did not work or
  had no use. Register backends with `Globals().backends_manager.add_backends(...)`.
- The eight methods of `ConfigurationSetter` for files (`set_storage_path`, `set_file_registry_path`,
  `set_file_download_path`, `enable_file_download`, `disable_file_download`,
  `set_file_integrity_check`, `disable_file_tags`, `add_file_extra_paths`). Each one raised a
  `KeyError`: there is no file manager here.

### Fixed

- `CubicSplineInterpolant` refuses knots that decrease. It gave wrong numbers without an error.
- Uneven knots with steps below about 1e-8, such as frequencies in Hz close together, counted as evenly
  spaced, and the compiled code then looked in the wrong place.
- A backend for CUDA 11 raised a `NotImplementedError` instead of loading. Not tested: there is no
  machine with CUDA 11 at hand.
- The derivatives of `CubicSplineSegment` in the C++ header `InterpolateDevice.hh` lacked the factors
  2, 3 and 6. Nothing in Python uses them, and nothing in the packages of the family. (#14)

## 0.1.1 and earlier

See the [tags](https://github.com/lisa-analysis-tools/GPUBackendTools/tags).
