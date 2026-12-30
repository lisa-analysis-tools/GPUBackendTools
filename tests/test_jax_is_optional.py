"""JAX is imported when its backend is asked for, and not with the package."""

import subprocess
import sys
import unittest

HOOK = """
import sys

class NoJax:
    asked = []
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("jax", "jaxlib"):
            self.asked.append(name)
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)

sys.meta_path.insert(0, NoJax())
import gpubackendtools
assert NoJax.asked == [], NoJax.asked
"""


class JaxIsOptionalTest(unittest.TestCase):
    def _run(self, code):
        out = subprocess.run([sys.executable, "-c", HOOK + code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_the_package_does_not_ask_for_jax(self):
        self._run("")

    def test_without_jax_the_backend_is_not_available(self):
        self._run("""
assert not gpubackendtools.has_backend("gbt_jax")
assert NoJax.asked
assert gpubackendtools.has_backend("gbt_cpu")
""")


if __name__ == "__main__":
    unittest.main()
