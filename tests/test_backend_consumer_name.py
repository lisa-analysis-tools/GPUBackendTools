"""The base class has a new name; the earlier one is the same class (issue #2)."""

import unittest

import gpubackendtools
from gpubackendtools import parallelbase


class BackendConsumerNameTest(unittest.TestCase):
    def test_earlier_names(self):
        self.assertIs(gpubackendtools.ParallelModuleBase, gpubackendtools.BackendConsumer)
        self.assertIs(parallelbase.GBTParallelModuleBase, parallelbase.GBTBackendConsumer)


if __name__ == "__main__":
    unittest.main()
