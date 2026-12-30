"""The backend lookups, the options, and what ``from gpubackendtools import *`` brings."""

import os
import subprocess
import sys
import unittest
from unittest import mock

import gpubackendtools
from gpubackendtools import exceptions
from gpubackendtools.gpubackendtools import BackendMethods, Cuda11xBackend, CpuBackend
from gpubackendtools.utils.config import Configuration


class HasBackendTest(unittest.TestCase):
    def test_an_alias_asks_for_any_cuda_backend_of_the_package(self):
        flavors = ("cuda13x", "cuda12x", "cuda11x")
        expected = any(gpubackendtools.has_backend(f"gbt_{f}") for f in flavors)
        self.assertEqual(gpubackendtools.has_backend("gbt_cuda"), expected)
        self.assertEqual(gpubackendtools.has_backend("gbt_gpu"), expected)

    def test_other_names_are_refused(self):
        for name in ("cuda", "gpu", "cpu", "nobody_cuda"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                gpubackendtools.has_backend(name)


class LoaderTest(unittest.TestCase):
    def test_a_cuda_11_backend_uses_its_own_loader(self):
        class Mine(Cuda11xBackend):
            _name = "mine_cuda11x"
            _backend_name = "mine_backend_cuda11x"

            @staticmethod
            def cuda11x_module_loader():
                return BackendMethods(xp="mine")

        def check(name, backend_module_name, cuda_min, cuda_max, module_loader, dynlib_loader):
            return module_loader()

        with mock.patch.object(Mine, "check_cuda_backend", staticmethod(check)):
            self.assertEqual(Mine().xp, "mine")

    def test_the_abstract_loader_says_so(self):
        with self.assertRaises(NotImplementedError):
            CpuBackend.cpu_methods_loader()


class OptionsTest(unittest.TestCase):
    def test_an_unknown_log_level(self):
        with self.assertRaises(exceptions.ConfigurationValidationError):
            Configuration(env_vars={"GPUBACKENDTOOLS_LOG_LEVEL": "loud"})

    def test_enabled_backends_has_no_effect_and_is_refused(self):
        with self.assertRaisesRegex(exceptions.ConfigurationValidationError, "no effect"):
            Configuration(env_vars={"GPUBACKENDTOOLS_ENABLED_BACKENDS": "gbt_cpu"})
        config = Configuration(env_vars={"GPUBACKENDTOOLS_ENABLED_BACKENDS": ""})
        self.assertFalse(any(config.enabled_backends))

    def test_the_error_reaches_the_user_at_import(self):
        out = subprocess.run(
            [sys.executable, "-c", "import gpubackendtools"],
            env={**os.environ, "GPUBACKENDTOOLS_ENABLED_BACKENDS": "gbt_cpu"},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("GPUBACKENDTOOLS_ENABLED_BACKENDS", out.stderr)


class NamesTest(unittest.TestCase):
    def test_every_public_name_exists(self):
        for module in (gpubackendtools, gpubackendtools.cutils, gpubackendtools.globals):
            for name in module.__all__:
                self.assertTrue(hasattr(module, name), f"{module.__name__}.{name}")


if __name__ == "__main__":
    unittest.main()
