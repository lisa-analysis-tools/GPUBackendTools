#include <stdexcept>
#include <string>

#include "gbt_global.h"
#include "Interpolate.hh"

#ifdef __CUDACC__
#include "cusparse_v2.h"
#else
#include <vector>
// Only interpolate() needs LAPACK. A package that compiles this file and does not call it
// defines GBT_WITHOUT_LAPACK, and links none.
#ifndef GBT_WITHOUT_LAPACK
#include "lapacke.h"
#endif
#endif

#define NUM_THREADS_INTERPOLATE 256


// See scipy CubicSpline implementation, it matches that
CUDA_DEVICE
void prep_splines(int i, int length, int interp_i, int ninterps, double *b, double *ud, double *diag, double *ld, double *x, double *y)
{
  double dx1, dx2, d, slope1, slope2;
  int ind0x, ind1x, ind2x, ind0y, ind1y, ind2y, ind_out;

  double xval0, xval1, xval2, yval1;

  // get proper frequency array since it is given once for all modes
  
  // fill values in spline initial computations
  // get indices into the 1D arrays
  // compute necessary quantities
  // fill the diagonals
  if (i == length - 1)
  {

    ind0y = interp_i * length + (length - 3);
    ind1y = interp_i * length + (length - 2);
    ind2y = interp_i * length + (length - 1);

    ind0x = interp_i * length + (length - 3);
    ind1x = interp_i * length + (length - 2);
    ind2x = interp_i * length + (length - 1);

    ind_out = interp_i * length + (length - 1);

    xval0 = x[ind0x];
    xval1 = x[ind1x];
    xval2 = x[ind2x];

    dx1 = xval1 - xval0;
    dx2 = xval2 - xval1;
    d = xval2 - xval0;

    yval1 = y[ind1y];

    slope1 = (yval1 - y[ind0y]) / dx1;
    slope2 = (y[ind2y] - yval1) / dx2;

    b[ind_out] = ((dx2 * dx2 * slope1 +
                   (2 * d + dx2) * dx1 * slope2) /
                  d);
    diag[ind_out] = dx1;
    ld[ind_out] = d;
    ud[ind_out] = 0.0;
  }
  else if (i == 0)
  {

    ind0y = interp_i * length + 0;
    ind1y = interp_i * length + 1;
    ind2y = interp_i * length + 2;

    ind0x = interp_i * length + 0;
    ind1x = interp_i * length + 1;
    ind2x = interp_i * length + 2;

    ind_out = interp_i * length + 0;

    xval0 = x[ind0x];
    xval1 = x[ind1x];
    xval2 = x[ind2x];

    dx1 = xval1 - xval0;
    dx2 = xval2 - xval1;
    d = xval2 - xval0;

    yval1 = y[ind1y];

    // amp
    slope1 = (yval1 - y[ind0y]) / dx1;
    slope2 = (y[ind2y] - yval1) / dx2;

    b[ind_out] = ((dx1 + 2 * d) * dx2 * slope1 +
                  dx1 * dx1 * slope2) /
                 d;
    ud[ind_out] = d;
    ld[ind_out] = 0.0;
    diag[ind_out] = dx2;
  }
  else
  {

    ind0y = interp_i * length + (i - 1);
    ind1y = interp_i * length + (i + 0);
    ind2y = interp_i * length + (i + 1);

    ind0x = interp_i * length + (i - 1);
    ind1x = interp_i * length + (i + 0);
    ind2x = interp_i * length + (i + 1);

    ind_out = interp_i * length + i;

    xval0 = x[ind0x];
    xval1 = x[ind1x];
    xval2 = x[ind2x];

    dx1 = xval1 - xval0;
    dx2 = xval2 - xval1;

    yval1 = y[ind1y];

    // amp
    slope1 = (yval1 - y[ind0y]) / dx1;
    slope2 = (y[ind2y] - yval1) / dx2;

    b[ind_out] = 3.0 * (dx2 * slope1 + dx1 * slope2);
    diag[ind_out] = 2 * (dx1 + dx2);
    ud[ind_out] = dx1;
    ld[ind_out] = dx2;
  }
}

CUDA_KERNEL
void fill_B(double *freqs_arr, double *y_all, double *B, double *upper_diag, double *diag, double *lower_diag,
            int ninterps, int length)
{

#ifdef __CUDACC__

  int start1 = blockIdx.x;
  int end1 = ninterps;
  int diff1 = gridDim.x;

#else

  int start1 = 0;
  int end1 = ninterps;
  int diff1 = 1;

#endif
  for (int interp_i = start1;
       interp_i < end1; // 2 for re and im
       interp_i += diff1)
  {

#ifdef __CUDACC__

    int start2 = threadIdx.x;
    int end2 = length;
    int diff2 = blockDim.x;

#else

    int start2 = 0;
    int end2 = length;
    int diff2 = 1;

#endif
    for (int i = start2;
         i < end2;
         i += diff2)
    {
        prep_splines(i, length, interp_i, ninterps, B, upper_diag, diag, lower_diag, freqs_arr, y_all);
    }
  }
}

#ifdef __CUDACC__
// Throws on a cuSPARSE error; the Python bindings turn that into a RuntimeError.
static void check_cusparse(cusparseStatus_t status, const char *file, int line)
{
  if (status != CUSPARSE_STATUS_SUCCESS)
  {
    cudaGetLastError(); // as in gpuAssert
    throw std::runtime_error(std::string("cuSPARSE: ") + cusparseGetErrorString(status) +
                             " " + file + " " + std::to_string(line));
  }
}

#define CUSPARSE_CALL(X) check_cusparse((X), __FILE__, __LINE__)

// Handle and buffer of the solver, released also when a call in between fails.
struct CusparseWorkspace
{
  cusparseHandle_t handle = nullptr;
  void *buffer = nullptr;
  ~CusparseWorkspace()
  {
    if (handle) cusparseDestroy(handle);
    if (buffer) cudaFree(buffer);
  }
};
#endif

#if defined(__CUDACC__) || !defined(GBT_WITHOUT_LAPACK)
// See scipy CubicSpline implementation, it matches that
// this is for solving the banded matrix equation
void interpolate_kern(int m, int n, double *a, double *b, double *c, double *d_in)
{
#ifdef __CUDACC__
  size_t bufferSizeInBytes;

  CusparseWorkspace work;

  CUSPARSE_CALL(cusparseCreate(&work.handle));
  CUSPARSE_CALL(cusparseDgtsv2StridedBatch_bufferSizeExt(work.handle, m, a, b, c, d_in, n, m, &bufferSizeInBytes));
  gpuErrchk(cudaMalloc(&work.buffer, bufferSizeInBytes));

  CUSPARSE_CALL(cusparseDgtsv2StridedBatch(work.handle,
                                           m,
                                           a, // dl
                                           b, // diag
                                           c, // du
                                           d_in,
                                           n,
                                           m,
                                           work.buffer));

#else

// use lapack on CPU
for (int j = 0;
      j < n;
      j += 1)
{
  int info = LAPACKE_dgtsv(LAPACK_COL_MAJOR, m, 1, &a[j * m + 1], &b[j * m], &c[j * m], &d_in[j * m], m);
  // if (info != m) printf("lapack info check: %d\n", info);
}

#endif
}
#endif // GBT_WITHOUT_LAPACK

// See Scipy CubicSpline for more information
CUDA_DEVICE
void fill_coefficients(int i, int length, int interp_i, int ninterps, double *dydx, double *x, double *y, double *coeff1, double *coeff2, double *coeff3)
{
  double slope, t, dydx_i;

  int ind_i = interp_i * length + i;
  int ind_ip1 = interp_i * length + (i + 1);

  double dx = x[ind_ip1] - x[ind_i];

  slope = (y[ind_ip1] - y[ind_i]) / dx;

  dydx_i = dydx[ind_i];

  t = (dydx_i + dydx[ind_ip1] - 2 * slope) / dx;

  coeff1[ind_i] = dydx_i;
  coeff2[ind_i] = (slope - dydx_i) / dx - t;
  coeff3[ind_i] = t / dx;
}

CUDA_KERNEL
void set_spline_constants(double *x, double *y, double *c1, double *c2, double *c3, double *B,
                          int ninterps, int length)
{

  double df;
#ifdef __CUDACC__
  int start1 = blockIdx.x;
  int end1 = ninterps;
  int diff1 = gridDim.x;
#else

  int start1 = 0;
  int end1 = ninterps;
  int diff1 = 1;

#endif

  for (int interp_i = start1;
       interp_i < end1; // 2 for re and im
       interp_i += diff1)
  {
    // int freqArr_i = sub_i; // int(sub_i / num_intermediates);

#ifdef __CUDACC__
    int start2 = threadIdx.x;
    int end2 = length - 1;
    int diff2 = blockDim.x;
#else

    int start2 = 0;
    int end2 = length - 1;
    int diff2 = 1;

#endif
    for (int i = start2;
         i < end2;
         i += diff2)
    {

      int lead_ind = interp_i * length;
      fill_coefficients(i, length, interp_i, ninterps, B, x,
                        y,
                        c1,
                        c2,
                        c3);
    }
  }
}

#if defined(__CUDACC__) || !defined(GBT_WITHOUT_LAPACK)
void interpolate(double *x, double *propArrays,
                 double *B, double *upper_diag, double *diag, double *lower_diag,
                 int length, int ninterps)
{

  int nblocks = std::ceil((ninterps + NUM_THREADS_INTERPOLATE - 1) / NUM_THREADS_INTERPOLATE);

  // these are used for both coefficients and diagonals because they are the same size and
  // this reduces the total memory needed
  double *c1 = upper_diag;
  double *c2 = diag;
  double *c3 = lower_diag;

  // process is fill the B matrix which is banded.
  // solve banded matrix equation for spline coefficients
  // Fill the spline coefficients properly

#ifdef __CUDACC__
  fill_B<<<nblocks, NUM_THREADS_INTERPOLATE>>>(x, propArrays, B, upper_diag, diag, lower_diag, ninterps, length);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());

  interpolate_kern(length, ninterps, lower_diag, diag, upper_diag, B);

  set_spline_constants<<<nblocks, NUM_THREADS_INTERPOLATE>>>(x, propArrays, c1, c2, c3, B,
                                                             ninterps, length);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());
#else
  fill_B(x, propArrays, B, upper_diag, diag, lower_diag, ninterps, length);

  interpolate_kern(length, ninterps, lower_diag, diag, upper_diag, B);

  set_spline_constants(x, propArrays, c1, c2, c3, B,
                       ninterps, length);
#endif
}
#endif // GBT_WITHOUT_LAPACK


// CubicSpline::get_window / get_cublic_spline_segment / eval_single / eval
// were moved to InterpolateDevice.hh as inline device methods so downstream
// `.cu` translation units can evaluate splines without linking against this
// archive. The host-launcher path (`eval_kernel` + `eval_wrap`) below still
// lives here.

CUDA_KERNEL
void eval_kernel(CubicSpline *spline, double *y_new, double *x_new, int *spline_index, int N)
{
    spline->eval(y_new, x_new, spline_index, N);
}

void eval_wrap(CubicSpline *spline, double *y_new, double *x_new, int *spline_index, int N)
{
#ifdef __CUDACC__
    int nblocks = std::ceil((N + NUM_THREADS_INTERPOLATE - 1) / NUM_THREADS_INTERPOLATE);

    // copy this class to device
    CubicSpline *d_spline;
    gpuErrchk(cudaMalloc(&d_spline, sizeof(CubicSpline)));
    gpuErrchk(cudaMemcpy(d_spline, spline, sizeof(CubicSpline), cudaMemcpyHostToDevice));

    eval_kernel<<<nblocks, NUM_THREADS_INTERPOLATE>>>(d_spline, y_new, x_new, spline_index, N);
    cudaDeviceSynchronize();
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaFree(d_spline));

#else
    spline->eval(y_new, x_new, spline_index, N);
#endif
}

#ifndef __CUDACC__

CubicSpline fit_cubic_spline_thomas(double *x, double *y,
                                    double *c1, double *c2, double *c3,
                                    double *B,
                                    int length, int spline_type)
{
    // 1. Fill the not-a-knot tridiagonal system: B is the rhs, c1 / c2 / c3
    //    double as upper / main / lower diagonals. prep_splines uses
    //    interp_i*length + i indexing; with interp_i = 0 the offsets reduce
    //    to plain `i`, so we treat the inputs as a single-row layout.
    for (int i = 0; i < length; ++i)
    {
        prep_splines(i, length, /*interp_i=*/0, /*ninterps=*/1,
                     B, c1, c2, c3, x, y);
    }

    // 2. Thomas tridiagonal sweep, in place. c2 is the working main diagonal;
    //    B becomes the dy/dx solution vector on exit.
    for (int i = 1; i < length; ++i)
    {
        double w = c3[i] / c2[i - 1];
        c2[i] -= w * c1[i - 1];
        B[i]  -= w * B[i - 1];
    }
    B[length - 1] /= c2[length - 1];
    for (int i = length - 2; i >= 0; --i)
    {
        B[i] = (B[i] - c1[i] * B[i + 1]) / c2[i];
    }

    // 3. Convert derivatives in B into the final spline coefficients. This
    //    overwrites c1, c2, c3 — the diagonals are no longer needed.
    for (int i = 0; i < length - 1; ++i)
    {
        fill_coefficients(i, length, /*interp_i=*/0, /*ninterps=*/1,
                          B, x, y, c1, c2, c3);
    }

    return CubicSpline(x, y, c1, c2, c3, /*ninterps=*/1, length, spline_type);
}

void fit_cubic_spline_thomas_run(double *x, double *y,
                                 double *c1, double *c2, double *c3,
                                 double *B,
                                 int length, int spline_type)
{
    fit_cubic_spline_thomas(x, y, c1, c2, c3, B, length, spline_type);
}

#endif // !__CUDACC__

#ifdef __CUDACC__

CUDA_KERNEL
void fit_cubic_spline_pcr_launch(double *x, double *y,
                                 double *c1, double *c2, double *c3,
                                 double *B,
                                 int length, int spline_type)
{
    extern __shared__ double pcr_smem[];
    fit_cubic_spline_pcr(x, y, c1, c2, c3, B, pcr_smem, length, spline_type);
}

void fit_cubic_spline_pcr_run(double *x, double *y,
                              double *c1, double *c2, double *c3,
                              double *B,
                              int length, int spline_type)
{
    int threads = (length < NUM_THREADS_INTERPOLATE) ? length : NUM_THREADS_INTERPOLATE;
    if (threads < 1) threads = 1;
    size_t shared_bytes = (size_t)8 * (size_t)length * sizeof(double);
    fit_cubic_spline_pcr_launch<<<1, threads, shared_bytes>>>(x, y, c1, c2, c3, B, length, spline_type);
    cudaDeviceSynchronize();
    gpuErrchk(cudaGetLastError());
}

CUDA_DEVICE
CubicSpline fit_cubic_spline_pcr(double *x, double *y,
                                 double *c1, double *c2, double *c3,
                                 double *B,
                                 double *pcr_scratch,
                                 int length, int spline_type)
{
    // Lay out the caller-provided scratch as four (a, b, c, d) ping-pong
    // pairs. Each "buffer" is `length` doubles; src indexes the current
    // state, dst receives the next reduction step, and we swap each
    // iteration.
    double *a_buf[2] = { pcr_scratch + 0 * length, pcr_scratch + 1 * length };
    double *b_buf[2] = { pcr_scratch + 2 * length, pcr_scratch + 3 * length };
    double *c_buf[2] = { pcr_scratch + 4 * length, pcr_scratch + 5 * length };
    double *d_buf[2] = { pcr_scratch + 6 * length, pcr_scratch + 7 * length };

    // 1. Build the tridiagonal system. prep_splines writes the rhs into B
    //    and the upper / main / lower diagonals into c1 / c2 / c3 (with
    //    interp_i = 0, ninterps = 1 the offsets reduce to plain `i`).
    for (int i = threadIdx.x; i < length; i += blockDim.x)
    {
        prep_splines(i, length, /*interp_i=*/0, /*ninterps=*/1,
                     B, c1, c2, c3, x, y);
    }
    __syncthreads();

    // 2. Stage into the scratch ping-pong. a = c3 (lower), b = c2 (diag),
    //    c = c1 (upper), d = B (rhs).
    int src = 0, dst = 1;
    for (int i = threadIdx.x; i < length; i += blockDim.x)
    {
        a_buf[src][i] = c3[i];
        b_buf[src][i] = c2[i];
        c_buf[src][i] = c1[i];
        d_buf[src][i] = B[i];
    }
    __syncthreads();

    // 3. PCR sweep. At step k each row i is recombined with rows i ± stride
    //    (stride = 2^(k-1)) to eliminate x_{i±stride}. Stride doubles each
    //    iteration; once stride >= length both neighbors are out of bounds
    //    and the system is fully decoupled, giving x_i = d_i / b_i.
    for (int stride = 1; stride < length; stride <<= 1)
    {
        for (int i = threadIdx.x; i < length; i += blockDim.x)
        {
            double a_i = a_buf[src][i];
            double b_i = b_buf[src][i];
            double c_i = c_buf[src][i];
            double d_i = d_buf[src][i];

            int im = i - stride;
            int ip = i + stride;

            double alpha = 0.0, beta = 0.0;
            double am = 0.0, cm = 0.0, dm = 0.0;
            double ap = 0.0, cp = 0.0, dp = 0.0;

            if (im >= 0)
            {
                am = a_buf[src][im];
                cm = c_buf[src][im];
                dm = d_buf[src][im];
                alpha = -a_i / b_buf[src][im];
            }
            if (ip < length)
            {
                ap = a_buf[src][ip];
                cp = c_buf[src][ip];
                dp = d_buf[src][ip];
                beta = -c_i / b_buf[src][ip];
            }

            a_buf[dst][i] = alpha * am;
            b_buf[dst][i] = b_i + alpha * cm + beta * ap;
            c_buf[dst][i] = beta * cp;
            d_buf[dst][i] = d_i + alpha * dm + beta * dp;
        }
        __syncthreads();

        int tmp = src;
        src = dst;
        dst = tmp;
    }

    // 4. Decoupled solve. Write dy/dx solution back to B.
    for (int i = threadIdx.x; i < length; i += blockDim.x)
    {
        B[i] = d_buf[src][i] / b_buf[src][i];
    }
    __syncthreads();

    // 5. Convert derivatives in B into the final spline coefficients.
    for (int i = threadIdx.x; i < length - 1; i += blockDim.x)
    {
        fill_coefficients(i, length, /*interp_i=*/0, /*ninterps=*/1,
                          B, x, y, c1, c2, c3);
    }
    __syncthreads();

    return CubicSpline(x, y, c1, c2, c3, /*ninterps=*/1, length, spline_type);
}

#endif // __CUDACC__

// ---------------------------------------------------------------------------
// Host-callable launcher for gbt_fit_uniform_cubic_splines (batches M_spl
// uniform-grid series in a single shared PCR/Thomas reduction).
// ---------------------------------------------------------------------------
#ifdef __CUDACC__
#define GBT_UNIFORM_BATCH_MAX_M 32
CUDA_KERNEL
void fit_uniform_cubic_splines_kernel(
    int M_spl, int n, double h,
    double *y_flat, double *c1_flat, double *c2_flat, double *c3_flat)
{
    extern __shared__ double pcr_abc[];
    double *y_ptrs[GBT_UNIFORM_BATCH_MAX_M];
    double *c1_ptrs[GBT_UNIFORM_BATCH_MAX_M];
    double *c2_ptrs[GBT_UNIFORM_BATCH_MAX_M];
    double *c3_ptrs[GBT_UNIFORM_BATCH_MAX_M];
    const int start_s = blockIdx.x * GBT_UNIFORM_BATCH_MAX_M;
    const int count = (start_s + GBT_UNIFORM_BATCH_MAX_M <= M_spl)
                          ? GBT_UNIFORM_BATCH_MAX_M
                          : (M_spl - start_s);
    for (int s = 0; s < count; ++s)
    {
        const size_t off = (size_t)(start_s + s) * (size_t)n;
        y_ptrs[s] = y_flat + off;
        c1_ptrs[s] = c1_flat + off;
        c2_ptrs[s] = c2_flat + off;
        c3_ptrs[s] = c3_flat + off;
    }
    gbt_fit_uniform_cubic_splines(count, n, h, y_ptrs, c1_ptrs, c2_ptrs, c3_ptrs, pcr_abc);
}
#endif

void fit_uniform_cubic_splines_run(int M_spl, int n, double h,
                                   double *y_flat, double *c1_flat,
                                   double *c2_flat, double *c3_flat)
{
    if (M_spl <= 0) return;
    if (n < 3) throw std::invalid_argument("A cubic spline needs at least 3 points.");
#ifdef __CUDACC__
    int threads = 32;
    while (threads < n && threads < NUM_THREADS_INTERPOLATE)
        threads <<= 1;
    const int nblocks = (M_spl + GBT_UNIFORM_BATCH_MAX_M - 1) / GBT_UNIFORM_BATCH_MAX_M;
    const size_t smem_bytes = (size_t)6 * (size_t)n * sizeof(double);
    // The scratch space of one series has to fit in the shared memory of one block.
    int device = 0, smem_max = 0;
    gpuErrchk(cudaGetDevice(&device));
    gpuErrchk(cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (smem_bytes > (size_t)smem_max)
        throw std::invalid_argument(
            "Series too long for the batched uniform spline on this GPU: at most " +
            std::to_string((size_t)smem_max / (6 * sizeof(double))) + " points.");
    if (smem_bytes > 48 * 1024)
    {
        gpuErrchk(cudaFuncSetAttribute(
            fit_uniform_cubic_splines_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes));
    }
    fit_uniform_cubic_splines_kernel<<<nblocks, threads, smem_bytes>>>(
        M_spl, n, h, y_flat, c1_flat, c2_flat, c3_flat);
    cudaDeviceSynchronize();
    gpuErrchk(cudaGetLastError());
#else
    std::vector<double *> y_ptrs((size_t)M_spl), c1_ptrs((size_t)M_spl),
        c2_ptrs((size_t)M_spl), c3_ptrs((size_t)M_spl);
    for (int s = 0; s < M_spl; ++s)
    {
        const size_t off = (size_t)s * (size_t)n;
        y_ptrs[s] = y_flat + off;
        c1_ptrs[s] = c1_flat + off;
        c2_ptrs[s] = c2_flat + off;
        c3_ptrs[s] = c3_flat + off;
    }
    std::vector<double> scratch((size_t)2 * (size_t)n);
    gbt_fit_uniform_cubic_splines(
        M_spl, n, h, y_ptrs.data(), c1_ptrs.data(), c2_ptrs.data(), c3_ptrs.data(),
        scratch.data());
#endif
}

// CubicSpline::even_sampled_search / binary_search moved to
// InterpolateDevice.hh (header-only).


