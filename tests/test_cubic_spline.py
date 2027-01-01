import unittest
import numpy as np
import warnings
import os

path_to_file = os.path.dirname(__file__)

from gpubackendtools.interpolate import CubicSplineInterpolant

try:
    import cupy as cp

    gpu_available = True

except (ModuleNotFoundError, ImportError) as e:
    pass

    warnings.warn(
        "CuPy is not installed or a gpu is not available. If trying to run on a gpu, please install CuPy."
    )
    gpu_available = False

from scipy.interpolate import CubicSpline as CubicSpline_scipy

CUBIC_SPLINE_LINEAR_SPACING = 1
CUBIC_SPLINE_LOG10_SPACING = 2

class CubicSplineTest(unittest.TestCase):
    def test_cubic_spline(self):
        force_backend = "cpu" if not gpu_available else "gpu"
        
        N = 1000
        x_in = np.linspace(0.0, 1.0, N)
        y_in = x_in ** 3 + x_in ** 2 + x_in ** 1 + x_in
        
        spl_scipy = CubicSpline_scipy(x_in, y_in)

        our_spl = CubicSplineInterpolant(x_in[None, :], y_in[None, :], force_backend="cpu")
        x_new = np.random.uniform(x_in[0], x_in[-1], size=10000)
        scipy_check = spl_scipy(x_new)

        our_check = our_spl(x_new[None, :])
        self.assertTrue(np.allclose(our_check[0], scipy_check))

    def test_cubic_spline_tiled(self):
        force_backend = "cpu" if not gpu_available else "gpu"
        
        N = 1000
        _x = np.linspace(0.0, 1.0, N)
        x_in = np.tile(_x, (2, 2, 1))
        y_in = np.tile((_x ** 3 + _x ** 2 + _x ** 1 + _x), (2, 2, 1))
        
        spl_scipy = CubicSpline_scipy(x_in[0, 0], y_in[0, 0])

        our_spl = CubicSplineInterpolant(x_in, y_in, force_backend="cpu")

        _x_new = np.random.uniform(_x[0], _x[-1], size=10000)
        scipy_check = spl_scipy(_x_new)
        x_new = np.tile(_x_new, (2, 2, 1))

        our_check = our_spl(x_new)
        self.assertTrue(np.allclose(our_check[0, 0], scipy_check))

    def test_cubic_spline_indexed(self):
        force_backend = "cpu" if not gpu_available else "gpu"
        
        N = 1000
        _x = np.linspace(0.0, 1.0, N)
        x_in = np.tile(_x, (2, 2, 1))
        y_in = np.tile((_x ** 3 + _x ** 2 + _x ** 1 + _x), (2, 2, 1))
        
        spl_scipy = CubicSpline_scipy(x_in[0, 0], y_in[0, 0])

        our_spl = CubicSplineInterpolant(x_in, y_in, force_backend="cpu")

        _x_new = np.random.uniform(_x[0], _x[-1], size=10000)
        scipy_check = spl_scipy(_x_new)
        x_new = np.tile(_x_new, (2, 1))
        ind_interps = np.array([1, 3])

        our_check = our_spl(x_new, ind_interps=ind_interps)
        self.assertTrue(np.allclose(our_check[0], scipy_check))

    def test_cubic_spline_c_backend(self):
        force_backend = "cpu" if not gpu_available else "gpu"
        xp = cp if gpu_available else np
        N = 1000
        _x = np.linspace(0.0, 1.0, N)
        x_in = np.tile(_x, (2, 2, 1))
        y_in = np.tile((_x ** 3 + _x ** 2 + _x ** 1 + _x), (2, 2, 1))

        spl_scipy = CubicSpline_scipy(x_in[0, 0], y_in[0, 0])

        our_spl = CubicSplineInterpolant(xp.asarray(x_in), xp.asarray(y_in), force_backend=force_backend)

        cpp_class = our_spl.cpp_class
        _x_new = np.random.uniform(_x[0], _x[-1], size=10000)
        scipy_check = spl_scipy(_x_new)\

        _y_new = xp.zeros_like(_x_new)
        cpp_class.eval_wrap(_y_new, xp.asarray(_x_new), xp.zeros_like(_x_new, dtype=np.int32), len(_x_new))
        if gpu_available:
            _y_new = _y_new.get()
        self.assertTrue(np.allclose(_y_new, scipy_check))


class SpacingTest(unittest.TestCase):
    """The compiled code finds the place of a point from the spacing, without a search."""

    def spline(self, x):
        x = np.atleast_2d(x)
        return CubicSplineInterpolant(x, np.sin(x), force_backend="cpu")

    def test_the_three_kinds(self):
        uneven = np.sort(np.random.default_rng(1).uniform(0.0, 1.0, 50))
        for start, width in ((0.0, 1.0), (1e9, 1e6), (1e-3, 1e-7), (-5.0, 1e-4)):
            with self.subTest(start=start, width=width):
                self.assertEqual(self.spline(start + width * np.linspace(0, 1, 50)).spline_type, 1)
                # close together is not the same as evenly spaced
                self.assertEqual(self.spline(start + width * uneven).spline_type, 3)
        for low in (1e-12, 1e-4, 1.0):
            self.assertEqual(self.spline(low * np.logspace(0, 3, 50)).spline_type, 2)
        # one uneven spline among even ones
        both = np.array([np.linspace(0, 1, 50), uneven])
        self.assertEqual(self.spline(both).spline_type, 3)

    def test_knots_have_to_increase(self):
        x = np.linspace(0.0, 1.0, 20)
        with self.assertRaisesRegex(ValueError, "have to increase"):
            self.spline(x[::-1])
        with self.assertRaisesRegex(ValueError, "have to increase"):
            self.spline(np.array([x, np.roll(x, 3)]))

    def test_wrong_shapes_say_what_to_do(self):
        x, y = np.linspace(0.0, 1.0, 20), np.zeros((3, 20))
        with self.assertRaisesRegex(ValueError, r"np\.tile"):
            CubicSplineInterpolant(x, y, force_backend="cpu")
        with self.assertRaisesRegex(ValueError, r"x\[None, :\]"):
            CubicSplineInterpolant(x, y[0], force_backend="cpu")
        with self.assertRaisesRegex(ValueError, r"\(3, 'number'\), not \(5,\)"):
            CubicSplineInterpolant(np.tile(x, (3, 1)), y, force_backend="cpu")(x[:5])

    def test_no_warning_for_knots_below_zero(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.spline(np.array([-1.0, -0.2, 0.0, 0.3, 2.0]))


class SingleSplineFitTest(unittest.TestCase):
    """Test the per-spline Thomas and PCR device functions exposed via pybind11.

    Each fit function fills (c1, c2, c3) in place from (x, y); we evaluate the
    resulting piecewise cubic at a grid of new points and compare against
    scipy's not-a-knot CubicSpline.
    """

    @staticmethod
    def _evaluate(x_new, x, y, c1, c2, c3, xp):
        inds = xp.searchsorted(x, x_new, side="right") - 1
        inds = xp.clip(inds, 0, len(x) - 2)
        dx = x_new - x[inds]
        return y[inds] + c1[inds] * dx + c2[inds] * dx ** 2 + c3[inds] * dx ** 3

    def _run_fit_and_compare(self, fit_func, xp, atol=1e-9):
        N = 128
        x_np = np.linspace(0.0, 1.0, N)
        y_np = x_np ** 3 + x_np ** 2 + x_np + 1.0

        x = xp.asarray(x_np)
        y = xp.asarray(y_np)
        c1 = xp.zeros(N, dtype=np.float64)
        c2 = xp.zeros(N, dtype=np.float64)
        c3 = xp.zeros(N, dtype=np.float64)
        B = xp.zeros(N, dtype=np.float64)

        fit_func(x, y, c1, c2, c3, B, N, CUBIC_SPLINE_LINEAR_SPACING)

        x_new_np = np.linspace(x_np[0] + 1e-6, x_np[-1] - 1e-6, 5000)
        scipy_y = CubicSpline_scipy(x_np, y_np)(x_new_np)

        x_new = xp.asarray(x_new_np)
        our_y = self._evaluate(x_new, x, y, c1, c2, c3, xp)
        if hasattr(our_y, "get"):
            our_y = our_y.get()

        self.assertTrue(np.allclose(our_y, scipy_y, atol=atol))

    def test_thomas_cpu(self):
        from gpubackendtools import get_backend
        backend = get_backend("gbt_cpu")
        self._run_fit_and_compare(backend.fit_cubic_spline_thomas, np)

    @unittest.skipUnless(gpu_available, "GPU not available")
    def test_pcr(self):
        from gpubackendtools import get_backend
        backend = get_backend("gbt_gpu")
        self._run_fit_and_compare(backend.fit_cubic_spline_pcr, cp)


class BatchedUniformSplineFitTest(unittest.TestCase):
    """Test the batched uniform-grid solver gbt_fit_uniform_cubic_splines on CPU and GPU."""

    @staticmethod
    def _to_np(arr):
        return arr.get() if hasattr(arr, "get") else np.asarray(arr)

    def _run_batch(self, backend_name, xp):
        from gpubackendtools import get_backend

        backend = get_backend("gbt_" + backend_name)
        rng = np.random.default_rng(202)
        cases = [(4, 3), (3, 4), (1, 32), (6, 64), (15, 32), (40, 128), (8, 512)]
        for M_spl, n in cases:
            with self.subTest(backend=backend_name, M_spl=M_spl, n=n):
                h = 0.075
                x_1d = np.arange(n, dtype=np.float64) * h
                freqs = rng.uniform(0.5, 3.0, size=(M_spl, 1))
                phases = rng.uniform(0.0, 2.0 * np.pi, size=(M_spl, 1))
                y_np = np.ascontiguousarray(np.sin(freqs * x_1d[None, :] + phases))

                y_dev = xp.asarray(y_np.ravel())
                c1 = xp.zeros_like(y_dev)
                c2 = xp.zeros_like(y_dev)
                c3 = xp.zeros_like(y_dev)
                backend.fit_uniform_cubic_splines(y_dev, c1, c2, c3, M_spl, n, h)

                c1_h = self._to_np(c1).reshape(M_spl, n)
                c2_h = self._to_np(c2).reshape(M_spl, n)
                c3_h = self._to_np(c3).reshape(M_spl, n)

                xq = np.linspace(0.0, x_1d[-1], 400)
                idx = np.clip(np.searchsorted(x_1d, xq, side="right") - 1, 0, n - 2)
                dx = xq - x_1d[idx]
                for s in range(M_spl):
                    sp = CubicSpline_scipy(x_1d, y_np[s])
                    got = y_np[s, idx] + dx * (c1_h[s, idx] + dx * (c2_h[s, idx] + dx * c3_h[s, idx]))
                    np.testing.assert_allclose(got, sp(xq), rtol=1e-12, atol=1e-12)
                    self.assertEqual(c1_h[s, -1], 0.0)
                    self.assertEqual(c2_h[s, -1], 0.0)
                    self.assertEqual(c3_h[s, -1], 0.0)

    def test_uniform_batch_cpu(self):
        self._run_batch("cpu", np)

    def test_uniform_batch_too_short(self):
        from gpubackendtools import get_backend

        y, c1, c2, c3 = (np.zeros(4) for _ in range(4))
        with self.assertRaises(ValueError):
            get_backend("gbt_cpu").fit_uniform_cubic_splines(y, c1, c2, c3, 2, 2, 0.1)

    @unittest.skipUnless(gpu_available, "GPU not available")
    def test_uniform_batch_gpu(self):
        self._run_batch("gpu", cp)

    @unittest.skipUnless(gpu_available, "GPU not available")
    def test_uniform_batch_cpu_gpu_parity(self):
        from gpubackendtools import get_backend

        be_cpu = get_backend("gbt_cpu")
        be_gpu = get_backend("gbt_gpu")
        rng = np.random.default_rng(7)
        M_spl, n, h = 15, 64, 0.1
        y_np = np.ascontiguousarray(rng.normal(size=(M_spl, n)))

        c1_c, c2_c, c3_c = (np.zeros(M_spl * n, dtype=np.float64) for _ in range(3))
        be_cpu.fit_uniform_cubic_splines(y_np.ravel(), c1_c, c2_c, c3_c, M_spl, n, h)

        y_g = cp.asarray(y_np.ravel())
        c1_g, c2_g, c3_g = (cp.zeros_like(y_g) for _ in range(3))
        be_gpu.fit_uniform_cubic_splines(y_g, c1_g, c2_g, c3_g, M_spl, n, h)

        np.testing.assert_allclose(c1_g.get(), c1_c, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(c2_g.get(), c2_c, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(c3_g.get(), c3_c, rtol=1e-12, atol=1e-12)
