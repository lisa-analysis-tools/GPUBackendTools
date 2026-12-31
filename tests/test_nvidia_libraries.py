"""The CUDA backends find NVIDIA's libraries in the pip wheels that NVIDIA publishes.

No GPU and no NVIDIA package is needed: empty files stand for the libraries.
"""

import ctypes
import importlib
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import gpubackendtools.cutils as cutils
import gpubackendtools.gpubackendtools as registry
from gpubackendtools.gpubackendtools import (
    Cuda12xBackend,
    Cuda13xBackend,
    MissingDependencies,
)

# Path of each library in its wheel, as published in December 2026. None of the wheels
# holds a nvidia/__init__.py.
WHEELS = {
    "cuda12x": (
        Cuda12xBackend.cuda12x_dynlib_loader,
        [
            "cuda_runtime/lib/libcudart.so.12",
            "cublas/lib/libcublas.so.12",
            "nvjitlink/lib/libnvJitLink.so.12",
            "cusparse/lib/libcusparse.so.12",
            "cuda_nvrtc/lib/libnvrtc.so.12",
        ],
    ),
    "cuda13x": (
        Cuda13xBackend.cuda13x_dynlib_loader,
        [
            "cu13/lib/libcudart.so.13",
            "cu13/lib/libcublas.so.13",
            "cu13/lib/libnvJitLink.so.13",
            "cu13/lib/libcusparse.so.12",
            "cu13/lib/libnvrtc.so.13",
        ],
    ),
}


class NvidiaLibrariesTest(unittest.TestCase):
    def _load(self, loader, files):
        """Run a loader with a site-packages that holds ``files``; return what it loaded."""
        loaded = []

        def load(name):
            if not os.path.isfile(name):
                raise OSError(f"{name}: cannot open shared object file")
            loaded.append(str(name))

        with tempfile.TemporaryDirectory() as site:
            root = pathlib.Path(site) / "nvidia"
            for file in files:
                (root / file).parent.mkdir(parents=True, exist_ok=True)
                (root / file).touch()
            with (
                mock.patch.object(sys, "path", [site]),
                mock.patch.dict(sys.modules),
                mock.patch.object(ctypes.cdll, "LoadLibrary", load),
                mock.patch.object(sys, "platform", "linux"),
            ):
                sys.modules.pop("nvidia", None)
                importlib.invalidate_caches()
                loader()
            return [os.path.relpath(name, root) for name in loaded]

    def test_loads_from_pip_wheels(self):
        for name, (loader, files) in WHEELS.items():
            with self.subTest(name):
                self.assertEqual(self._load(loader, files), files)

    def test_names_the_missing_package(self):
        for name, (loader, files) in WHEELS.items():
            with self.subTest(name):
                present = [file for file in files if "cusparse" not in file]
                with self.assertRaises(MissingDependencies) as caught:
                    self._load(loader, present)
                self.assertIn("nvidia-cusparse", str(caught.exception))
                self.assertNotIn("nvidia-cublas", str(caught.exception))

    def test_failed_load_is_seen_by_the_registry(self):
        # The loaders raise this one, the registry and the retry catch this one
        self.assertIs(
            cutils.BackendUnavailableException, registry.BackendUnavailableException
        )


if __name__ == "__main__":
    unittest.main()
