"""The backend lookups, the options, and what ``from gpubackendtools import *`` brings."""

import os
import re
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import gpubackendtools
from gpubackendtools import exceptions
from gpubackendtools.gpubackendtools import (
    BackendAccessException,
    BackendMethods,
    BackendsManager,
    BackendStatusUnloaded,
    CpuBackend,
    Cuda11xBackend,
    Cuda12xBackend,
    MissingDependencies,
)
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


class MessagesTest(unittest.TestCase):
    """What somebody reads who asks for a GPU that is not there."""

    def check(self, module):
        return Cuda12xBackend.check_cuda_backend("cuda12x", module, (12, 0), (13, 0), None)

    def test_a_missing_plug_in_is_called_by_its_own_name(self):
        for module, package in (
            ("absent_backend_cuda12x", "absent-cuda12x"),
            ("lisatools_backend_absent", "lisaanalysistools-cuda12x"),
            ("gbt_backend_absent", "gpubackendtools-cuda12x"),
        ):
            with self.subTest(module=module), self.assertRaises(MissingDependencies) as caught:
                self.check(module)
            self.assertIn(f"pip install {package}", str(caught.exception))
            self.assertIn("nvcc", str(caught.exception))

    def test_the_last_line_has_the_reason(self):
        class Absent(Cuda12xBackend):
            _name = "absent_cuda12x"
            _backend_name = "absent_backend_cuda12x"

            @staticmethod
            def cuda12x_module_loader():
                raise AssertionError("not reached")

        manager = BackendsManager.__new__(BackendsManager)
        manager._known_backends = {"absent_cuda12x": Absent}
        manager._registry = {"absent_cuda12x": BackendStatusUnloaded()}
        for lookup in (manager.get_backend, lambda name: manager.get_first_backend([name])):
            with self.assertRaisesRegex(BackendAccessException, "GPU code of absent for CUDA 12"):
                lookup("absent_cuda12x")


class PackageOfOnesOwnTest(unittest.TestCase):
    """The code on the page "Backends and the Registry" runs, with a plug-in made of Python."""

    def test_the_page(self):
        page = Path(__file__).parents[1] / "docs/source/user/gpubackendtools.rst"
        blocks = re.findall(r"^\.\. code-block:: python\n\n((?:    .*\n|\n)+)", page.read_text(), re.M)

        code = "\n".join(textwrap.dedent(block) for block in blocks)
        script = (
            "import sys, types\n"
            "plugin, ext = types.ModuleType('mypkg_backend_cpu'), types.ModuleType('mypkg_backend_cpu.ext')\n"
            "ext.compute = lambda x: 2 * x\n"
            "plugin.ext = ext\n"
            "sys.modules.update({'mypkg_backend_cpu': plugin, 'mypkg_backend_cpu.ext': ext})\n"
            + code
            + "\nassert list(Doubler()([1, 2])) == list(Doubler('cpu')([1, 2])) == [2, 4]\n"
        )
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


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
