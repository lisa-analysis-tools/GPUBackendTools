#ifndef __INTERPOLATE_DEVICE_HH__
#define __INTERPOLATE_DEVICE_HH__

// Header-only device-side cubic-spline evaluators. Downstream `.cu` files
// (LISAanalysistools, GBGPU, BBHx, FEW) `#include "InterpolateDevice.hh"`
// to evaluate a CubicSpline / CubicSplineSegment built upstream without
// linking against GBT's `Interpolate.cu` translation unit. Build/solve
// (LAPACKE tridiagonal, PCR, host launchers) stays in `Interpolate.hh`
// + `Interpolate.cu`.

#include "gbt_global.h"

#if defined(__CUDA_COMPILATION__) || defined(__CUDACC__)
#define CubicSpline CubicSplineGPU
#else
#define CubicSpline CubicSplineCPU
#endif

#define CUBIC_SPLINE_LINEAR_SPACING 1
#define CUBIC_SPLINE_LOG10_SPACING 2
#define CUBIC_SPLINE_GENERAL_SPACING 3

#if !defined(__CUDACC__)
#include <string>
#include <stdexcept>
#endif

class CubicSplineSegment{
   public:
    double x0;
    double y0;
    double c1;
    double c2;
    double c3;
    int spline_type;

    CUDA_DEVICE
    CubicSplineSegment(double x0_, double y0_, double c1_, double c2_, double c3_, int spline_type_)
    {
        x0 = x0_;
        y0 = y0_;
        c1 = c1_;
        c2 = c2_;
        c3 = c3_;
        spline_type = spline_type_;
    };
    CUDA_DEVICE
    double eval(double x_new)
    {
        double dx = x_new - x0;
        double out = y0 + c1 * dx + c2 * dx * dx + c3 * dx * dx * dx;
        return out;
    };
    CUDA_DEVICE
    double eval_single_derivative(double x_new)
    {
        double dx = x_new - x0;
        double out = c1 + 2.0 * c2 * dx + 3.0 * c3 * dx * dx;
        return out;
    };
    CUDA_DEVICE
    double eval_double_derivative(double x_new)
    {
        double dx = x_new - x0;
        double out = 2.0 * c2 + 6.0 * c3 * dx;
        return out;
    };
    CUDA_DEVICE
    double eval_triple_derivative(double x_new)
    {
        double out = 6.0 * c3;
        return out;
    };
};


class CubicSpline{
public:
    double *x0;
    double *y0;
    double *c1;
    double *c2;
    double *c3;
    int ninterps;
    int length;
    int spline_type;

    CUDA_CALLABLE_MEMBER
    CubicSpline(double *x0_, double *y0_, double *c1_, double *c2_, double *c3_, double ninterps_, int length_, int spline_type_)
    {
        x0 = x0_;
        y0 = y0_;
        c1 = c1_;
        c2 = c2_;
        c3 = c3_;
        ninterps = ninterps_;
        length = length_;
        spline_type = spline_type_;
    };

    CUDA_DEVICE
    void check_indexing(int spline_index, int index)
    {
        if (spline_index >= ninterps)
        {
#ifdef __CUDACC__
            printf("spline_index too high. (%d > %d)\n", spline_index, ninterps);
#else
            std::string error_str = "spline_index too high. (" + std::to_string(spline_index) + ">" + std::to_string(ninterps) + ")";
            throw std::invalid_argument(error_str);
#endif
        }
        if (index >= length)
        {
#ifdef __CUDACC__
            printf("index too high. (%d > %d)\n", index, length);
#else
            std::string error_str = "index too high. (" + std::to_string(index) + ">" + std::to_string(length) + ")";
            throw std::invalid_argument(error_str);
#endif
        }
    };

    CUDA_DEVICE
    double get_x0_val(int spline_index, int index)
    {
        check_indexing(spline_index, index);
        return x0[spline_index * length + index];
    };

    CUDA_DEVICE
    double get_y0_val(int spline_index, int index)
    {
        check_indexing(spline_index, index);
        return y0[spline_index * length + index];
    };

    CUDA_DEVICE
    double get_c1_val(int spline_index, int index)
    {
        check_indexing(spline_index, index);
        return c1[spline_index * length + index];
    };

    CUDA_DEVICE
    double get_c2_val(int spline_index, int index)
    {
        check_indexing(spline_index, index);
        return c2[spline_index * length + index];
    };

    CUDA_DEVICE
    double get_c3_val(int spline_index, int index)
    {
        check_indexing(spline_index, index);
        return c3[spline_index * length + index];
    };

    CUDA_DEVICE
    ~CubicSpline(){};

    CUDA_DEVICE
    int even_sampled_search(double *array, int nmin, int nmax, double x)
    {
        // Index relative to the grid origin: grids need not start at 0.
        double dx = array[nmin + 1] - array[nmin];
        return (int)floor((x - array[nmin]) / dx);
    }

    // Recursive binary search. Returns the nearest smaller neighbour of x in
    // array[nmin, nmax], else -1.
    CUDA_DEVICE
    int binary_search(double *array, int nmin, int nmax, double x)
    {
        if (x == array[nmin]) return nmin;

        int next;
        if (nmax > nmin)
        {
            int mid = nmin + (nmax - nmin) / 2;

            // Skip over duplicates.
            next = mid;
            while (array[mid] == array[next]) next++;

            if (x > array[mid] && x < array[next])
                return mid;

            if (array[mid] >= x)
                return binary_search(array, nmin, mid, x);

            return binary_search(array, next, nmax, x);
        }

        return -1;
    }

    CUDA_DEVICE
    int get_window(double x_new, int spline_index)
    {
        int window = 0;
        if (spline_type == CUBIC_SPLINE_LINEAR_SPACING)
        {
            // Subtract the grid origin: uniform grids need not start at 0.
            window = int((x_new - x0[spline_index * length + 0]) / (x0[spline_index * length + 1] - x0[spline_index * length + 0]));
        }
        else if (spline_type == CUBIC_SPLINE_LOG10_SPACING)
        {
            // Same origin correction in log10 space (origin need not be 1).
            window = int((log10(x_new) - log10(x0[spline_index * length + 0])) / (log10(x0[spline_index * length + 1]) - log10(x0[spline_index * length + 0])));
        }
        else if (spline_type == CUBIC_SPLINE_GENERAL_SPACING)
        {
            window = binary_search(&x0[spline_index * length], 0, length, x_new);
        }
        else
        {
#ifdef __CUDACC__
            // printf("BAD cubic spline type. (%d)\n", spline_type);
#else
            std::string error_str = "BAD cubic spline type. (" + std::to_string(spline_type) + ")";
            throw std::invalid_argument(error_str);
#endif
        }

        if ((window < 0) || (window >= length))
        {
#ifdef __CUDACC__
            if (window < 0) window = 0;
            if (window >= length) window = length - 1;
#else
            std::string error_str = "Outside spline." + std::to_string(window) + " " + std::to_string(length) + " " + std::to_string(x_new) + " [" + std::to_string(x0[spline_index * length + 0]) + ", " + std::to_string(x0[spline_index * length + length - 1]) + "]";
            throw std::invalid_argument(error_str);
#endif
        }

        return window;
    }

    CUDA_DEVICE
    CubicSplineSegment get_cublic_spline_segment(double x_new, int spline_index)
    {
        int window = get_window(x_new, spline_index);
        if (window == -2)
        {
#ifdef __CUDACC__
#else
            throw std::invalid_argument("BAD.");
#endif
        }
        int _index = spline_index * length + window;
        CubicSplineSegment segment(x0[_index], y0[_index], c1[_index], c2[_index], c3[_index], spline_type);
        return segment;
    }

    CUDA_DEVICE
    double eval_single(double x_new, int spline_index)
    {
        CubicSplineSegment segment = get_cublic_spline_segment(x_new, spline_index);
        return segment.eval(x_new);
    }

    CUDA_DEVICE
    void eval(double *y_new, double *x_new, int *spline_index, int N)
    {
#ifdef __CUDACC__
        int start1 = threadIdx.x + blockIdx.x * blockDim.x;
        int diff1 = gridDim.x * blockDim.x;
#else
        int start1 = 0;
        int diff1 = 1;
#endif
        for (int i = start1; i < N; i += diff1)
        {
            y_new[i] = eval_single(x_new[i], spline_index[i]);
        }
    }

    CUDA_DEVICE
    void dealloc(){};
};

// ---------------------------------------------------------------------------
// Header-only batched uniform-grid not-a-knot cubic spline solver (matches
// scipy CubicSpline / prep_splines + fill_coefficients to machine precision).
//
// Fits M_spl independent series sharing a uniform knot spacing h in ONE
// shared PCR matrix reduction on GPU (threads of a block cooperate; requires
// pcr_abc scratch of 6 * n doubles) or ONE shared Thomas factorization on CPU
// (requires pcr_abc scratch of 2 * n doubles).
//
// All threads in the block must enter with identical arguments on GPU.
// On exit, c1_arr[s][0..n-2], c2_arr[s][0..n-2], c3_arr[s][0..n-2] hold the
// cubic coefficients (and index n-1 is zeroed).
// ---------------------------------------------------------------------------
#ifdef __CUDACC__
__device__ __noinline__
#else
CUDA_DEVICE
#endif
static void gbt_fit_uniform_cubic_splines(
    int M_spl, int n, double h,
    double * const *y_arr, double * const *c1_arr,
    double * const *c2_arr, double * const *c3_arr,
    double *pcr_abc)
{
    if (n < 3 || M_spl <= 0) return;
    const double inv_h = 1.0 / h;
    if (n == 3)
    {
        if (THREAD_ZERO)
        {
            for (int s = 0; s < M_spl; ++s)
            {
                const double *y = y_arr[s];
                double *c1 = c1_arr[s], *c2 = c2_arr[s], *c3 = c3_arr[s];
                const double s1 = (y[1] - y[0]) * inv_h;
                const double s2 = (y[2] - y[1]) * inv_h;
                const double a2 = 0.5 * (s2 - s1) * inv_h;
                c1[0] = s1 - a2 * h;
                c2[0] = a2;
                c3[0] = 0.0;
                c1[1] = s1 + a2 * h;
                c2[1] = a2;
                c3[1] = 0.0;
                c1[2] = 0.0;
                c2[2] = 0.0;
                c3[2] = 0.0;
            }
        }
        CUDA_SYNC_THREADS;
        return;
    }
#ifdef __CUDA_ARCH__
    double *a_buf[2] = { pcr_abc + 0 * n, pcr_abc + 1 * n };
    double *b_buf[2] = { pcr_abc + 2 * n, pcr_abc + 3 * n };
    double *c_buf[2] = { pcr_abc + 4 * n, pcr_abc + 5 * n };

    for (int i = THREAD_START_X; i < n; i += BLOCK_INCR_X)
    {
        if (i == 0)
        {
            a_buf[0][0] = 0.0;
            b_buf[0][0] = 1.0;
            c_buf[0][0] = 2.0;
            for (int s = 0; s < M_spl; ++s)
            {
                const double *y = y_arr[s];
                c1_arr[s][0] = (2.5 * (y[1] - y[0]) + 0.5 * (y[2] - y[1])) * inv_h;
            }
        }
        else if (i == n - 1)
        {
            a_buf[0][i] = 2.0;
            b_buf[0][i] = 1.0;
            c_buf[0][i] = 0.0;
            for (int s = 0; s < M_spl; ++s)
            {
                const double *y = y_arr[s];
                c1_arr[s][i] = (0.5 * (y[n - 2] - y[n - 3]) + 2.5 * (y[n - 1] - y[n - 2])) * inv_h;
            }
        }
        else
        {
            a_buf[0][i] = 1.0;
            b_buf[0][i] = 4.0;
            c_buf[0][i] = 1.0;
            for (int s = 0; s < M_spl; ++s)
            {
                const double *y = y_arr[s];
                c1_arr[s][i] = 3.0 * (y[i + 1] - y[i - 1]) * inv_h;
            }
        }
    }
    CUDA_SYNC_THREADS;

    int src = 0, dst = 1;
    for (int stride = 1; stride < n; stride <<= 1)
    {
        for (int i = THREAD_START_X; i < n; i += BLOCK_INCR_X)
        {
            const double a_i = a_buf[src][i];
            const double b_i = b_buf[src][i];
            const double c_i = c_buf[src][i];
            const int im = i - stride;
            const int ip = i + stride;
            double alpha = 0.0, beta = 0.0;
            double am = 0.0, cm = 0.0;
            double ap = 0.0, cp = 0.0;
            if (im >= 0)
            {
                am = a_buf[src][im];
                cm = c_buf[src][im];
                alpha = -a_i / b_buf[src][im];
            }
            if (ip < n)
            {
                ap = a_buf[src][ip];
                cp = c_buf[src][ip];
                beta = -c_i / b_buf[src][ip];
            }
            a_buf[dst][i] = alpha * am;
            b_buf[dst][i] = b_i + alpha * cm + beta * ap;
            c_buf[dst][i] = beta * cp;
            for (int s = 0; s < M_spl; ++s)
            {
                const double *d_src = (src == 0) ? c1_arr[s] : c2_arr[s];
                double *d_dst       = (dst == 0) ? c1_arr[s] : c2_arr[s];
                double val = d_src[i];
                if (im >= 0) val += alpha * d_src[im];
                if (ip < n)  val += beta  * d_src[ip];
                d_dst[i] = val;
            }
        }
        CUDA_SYNC_THREADS;
        const int tmp = src; src = dst; dst = tmp;
    }

    for (int i = THREAD_START_X; i < n; i += BLOCK_INCR_X)
    {
        const double inv_b = 1.0 / b_buf[src][i];
        for (int s = 0; s < M_spl; ++s)
        {
            const double *d_src = (src == 0) ? c1_arr[s] : c2_arr[s];
            c3_arr[s][i] = d_src[i] * inv_b;
        }
    }
    CUDA_SYNC_THREADS;

    for (int s = 0; s < M_spl; ++s)
    {
        const double *y = y_arr[s];
        double *c1 = c1_arr[s], *c2 = c2_arr[s], *c3 = c3_arr[s];
        for (int i = THREAD_START_X; i < n - 1; i += BLOCK_INCR_X)
        {
            const double slope = (y[i + 1] - y[i]) * inv_h;
            const double d0 = c3[i];
            const double d1 = c3[i + 1];
            const double t  = (d0 + d1 - 2.0 * slope) * inv_h;
            c1[i] = d0;
            c2[i] = (slope - d0) * inv_h - t;
            a_buf[0][i] = t * inv_h;
        }
        CUDA_SYNC_THREADS;
        for (int i = THREAD_START_X; i < n - 1; i += BLOCK_INCR_X)
            c3[i] = a_buf[0][i];
        if (THREAD_ZERO)
        {
            c1[n - 1] = 0.0;
            c2[n - 1] = 0.0;
            c3[n - 1] = 0.0;
        }
        CUDA_SYNC_THREADS;
    }
#else
    double *inv_piv = pcr_abc;
    double *u_mod   = pcr_abc + n;
    inv_piv[0] = 1.0;
    u_mod[0]   = 2.0;
    for (int i = 1; i < n; ++i)
    {
        const double a_i = (i == n - 1) ? 2.0 : 1.0;
        const double b_i = (i == n - 1) ? 1.0 : 4.0;
        const double c_i = (i == n - 1) ? 0.0 : 1.0;
        const double piv = b_i - a_i * u_mod[i - 1];
        inv_piv[i] = 1.0 / piv;
        u_mod[i]   = c_i * inv_piv[i];
    }
    for (int s = 0; s < M_spl; ++s)
    {
        const double *y = y_arr[s];
        double *c1 = c1_arr[s], *c2 = c2_arr[s], *c3 = c3_arr[s];
        c3[0] = (2.5 * (y[1] - y[0]) + 0.5 * (y[2] - y[1])) * inv_h * inv_piv[0];
        for (int i = 1; i < n - 1; ++i)
        {
            const double rhs = 3.0 * (y[i + 1] - y[i - 1]) * inv_h;
            c3[i] = (rhs - c3[i - 1]) * inv_piv[i];
        }
        {
            const double rhs = (0.5 * (y[n - 2] - y[n - 3]) + 2.5 * (y[n - 1] - y[n - 2])) * inv_h;
            c3[n - 1] = (rhs - 2.0 * c3[n - 2]) * inv_piv[n - 1];
        }
        for (int i = n - 2; i >= 0; --i)
            c3[i] -= u_mod[i] * c3[i + 1];
        for (int i = 0; i < n - 1; ++i)
        {
            const double slope = (y[i + 1] - y[i]) * inv_h;
            const double d0 = c3[i];
            const double d1 = c3[i + 1];
            const double t  = (d0 + d1 - 2.0 * slope) * inv_h;
            c1[i] = d0;
            c2[i] = (slope - d0) * inv_h - t;
            c3[i] = t * inv_h;
        }
        c1[n - 1] = 0.0;
        c2[n - 1] = 0.0;
        c3[n - 1] = 0.0;
    }
#endif
}

#endif // __INTERPOLATE_DEVICE_HH__
