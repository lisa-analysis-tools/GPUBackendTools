Open TODOs
==========

Things in GPUBackendTools that are known and not finished. This is a list for developers.

Each entry says where it is, what is known, what would settle it, and since when it is open. When you
add a TODO to the code, add it here too, and name this page in the comment. When one is settled,
remove both. Last reviewed: 30 December 2026.

Backends and options
--------------------

**Should a bare flavor find the backend of the package that asks?**
``get_first_backend(["cuda12x", "cpu"])`` takes the first registered backend with that ending. This is
always ``gbt_cuda12x`` or ``gbt_cpu``, because GPUBackendTools registers first
(``BackendsManager.get_first_backend``, ``gpubackendtools.py``). The other packages pass prefixed names,
so nothing depends on it today.
*To settle it:* refuse bare flavors, or give the call the name of the package. *Open since September 2025.*

**Should the option** ``enabled_backends`` **work, or go?**
It can be set, but the registry does not use it: the backends of the other packages are not registered
yet when the options are read. A value is refused with an error that says so (``utils/config.py``).
*To settle it:* apply the option in ``BackendsManager.add_backends``, or remove it.
*Open since September 2025.*

**Requirements that nothing here imports.**
``jsonschema``, ``pydantic``, ``pyyaml``, ``requests``, ``rich``, ``tqdm`` and ``wrapt`` are in
``pyproject.toml`` for a file manager that was never brought over from FastEMRIWaveforms. Its options are
still there as comments (``utils/config.py``).
*To settle it:* check that no other package relies on getting them from here, then remove them.
*Open since December 2026.*

GPU
---

**The CUDA 11 backend has never been run in its present form.**
Until December 2026 ``Cuda11xBackend`` called its own abstract loader and could not work. This was
corrected by reading. There are no plug-ins for CUDA 11 any more, so only a build from source can use it.
*To settle it:* run it once on a machine with CUDA 11, or remove the flavor.
*Open since December 2026.*

JAX
---

**Points outside the spline, with JAX.**
``CubicSplineInterpolant.__call__`` assigns into arrays when a point is equal to the last knot or lies
outside the range. JAX arrays cannot be changed, so this fails with the ``gbt_jax`` backend
(``interpolate.py``).
*To settle it:* use ``xp.where`` in both places, and test it. *Open since October 2026.*
