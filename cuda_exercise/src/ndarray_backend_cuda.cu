#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace needle {
namespace cuda {

#define BASE_THREAD_NUM 256

#define TILE 4
typedef float scalar_t;
const size_t ELEM_SIZE = sizeof(scalar_t);

struct CudaArray {
  CudaArray(const size_t size) {
    cudaError_t err = cudaMalloc(&ptr, size * ELEM_SIZE);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    this->size = size;
  }
  ~CudaArray() { cudaFree(ptr); }
  size_t ptr_as_int() { return (size_t)ptr; }
  
  scalar_t* ptr;
  size_t size;
};

struct CudaDims {
  dim3 block, grid;
};

CudaDims CudaOneDim(size_t size) {
  /**
   * Utility function to get cuda dimensions for 1D call
   */
  CudaDims dim;
  size_t num_blocks = (size + BASE_THREAD_NUM - 1) / BASE_THREAD_NUM;
  dim.block = dim3(BASE_THREAD_NUM, 1, 1);
  dim.grid = dim3(num_blocks, 1, 1);
  return dim;
}

#define MAX_VEC_SIZE 8
struct CudaVec {
  uint32_t size;
  uint32_t data[MAX_VEC_SIZE];
};

CudaVec VecToCuda(const std::vector<uint32_t>& x) {
  CudaVec shape;
  if (x.size() > MAX_VEC_SIZE) throw std::runtime_error("Exceeded CUDA supported max dimesions");
  shape.size = x.size();
  for (size_t i = 0; i < x.size(); i++) {
    shape.data[i] = x[i];
  }
  return shape;
}

////////////////////////////////////////////////////////////////////////////////
// Fill call
////////////////////////////////////////////////////////////////////////////////

__global__ void FillKernel(scalar_t* out, scalar_t val, size_t size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = val;
}

void Fill(CudaArray* out, scalar_t val) {
  CudaDims dim = CudaOneDim(out->size);
  FillKernel<<<dim.grid, dim.block>>>(out->ptr, val, out->size);
}

////////////////////////////////////////////////////////////////////////////////
// Compact and setitem cals
////////////////////////////////////////////////////////////////////////////////

// Surface launch errors (bad config, illegal address from an earlier kernel) right away
// instead of at the next cudaMemcpy.
#define CUDA_CHECK_LAUNCH()                                                  \
  do {                                                                       \
    cudaError_t err_ = cudaGetLastError();                                   \
    if (err_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err_)); \
  } while (0)

// Untility function to convert contiguous index i to memory location from strides
__device__ size_t IndexToAddr(size_t gid, const CudaVec& shape, const CudaVec& strides,
                              size_t offset) {
  /**
   * Map a row-major (compact) position gid to its address in a strided buffer.  There is no
   * previous index to carry from on the GPU, so peel the multi-index off gid directly, last
   * dimension first:  idx[d] = gid % shape[d];  gid /= shape[d].
   * e.g. shape (2,3,4), strides (12,1,3), gid 9 -> idx (0,2,1) -> addr 0*12 + 2*1 + 1*3 = 5.
   */
  size_t addr = offset;
  for (int d = (int)shape.size - 1; d >= 0; d--) {
    addr += (gid % shape.data[d]) * strides.data[d];
    gid /= shape.data[d];
  }
  return addr;
}


__global__ void CompactKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                              CudaVec strides, size_t offset) {
  /**
   * The CUDA kernel for the compact opeation.  This should effectively map a single entry in the 
   * non-compact input a, to the corresponding item (at location gid) in the compact array out.
   * 
   * Args:
   *   a: CUDA pointer to a array
   *   out: CUDA point to out array
   *   size: size of out array
   *   shape: vector of shapes of a and out arrays (of type CudaVec, for past passing to CUDA kernel)
   *   strides: vector of strides of out array
   *   offset: offset of out array
   */
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  /// BEGIN YOUR SOLUTION
  // gather: thread gid owns out[gid]
  if (gid < size) out[gid] = a[IndexToAddr(gid, shape, strides, offset)];
  /// END YOUR SOLUTION
}

void Compact(const CudaArray& a, CudaArray* out, std::vector<uint32_t> shape,
             std::vector<uint32_t> strides, size_t offset) {
  /**
   * Compact an array in memory.  Unlike the C++ version, in CUDA this will primarily call the 
   * relevant CUDA kernel.  In this case, we illustrate how you should set this up (i.e., we give 
   * you the code for this fuction, and also the prototype for the CompactKernel() function).  For
   * the functions after this, however, you'll need to define these kernels as you see fit to 
   * execute the underlying function.
   * 
   * Args:
   *   a: non-compact represntation of the array, given as input
   *   out: compact version of the array to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *a* array (not out, which has compact strides)
   *   offset: offset of the *a* array (not out, which has zero offset, being compact)
   */

  // Nothing needs to be added here
  CudaDims dim = CudaOneDim(out->size);
  CompactKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, VecToCuda(shape),
                                         VecToCuda(strides), offset);
}


__global__ void EwiseSetitemKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                                   CudaVec strides, size_t offset) {
  // scatter: thread gid reads a[gid] (compact) and writes into the strided view of out
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[IndexToAddr(gid, shape, strides, offset)] = a[gid];
}

__global__ void ScalarSetitemKernel(scalar_t val, scalar_t* out, size_t size, CudaVec shape,
                                    CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[IndexToAddr(gid, shape, strides, offset)] = val;
}


void EwiseSetitem(const CudaArray& a, CudaArray* out, std::vector<uint32_t> shape,
                  std::vector<uint32_t> strides, size_t offset) {
  /**
   * Set items in a (non-compact) array using CUDA.  Yyou will most likely want to implement a
   * EwiseSetitemKernel() function, similar to those above, that will do the actual work.
   * 
   * Args:
   *   a: _compact_ array whose items will be written to out
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *out* array (not a, which has compact strides)
   *   offset: offset of the *out* array (not a, which has zero offset, being compact)
   */
  /// BEGIN YOUR SOLUTION
  // one thread per element of the (compact) source a, not per element of out's buffer
  CudaDims dim = CudaOneDim(a.size);
  EwiseSetitemKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, a.size, VecToCuda(shape),
                                              VecToCuda(strides), offset);
  CUDA_CHECK_LAUNCH();
  /// END YOUR SOLUTION
}



void ScalarSetitem(size_t size, scalar_t val, CudaArray* out, std::vector<uint32_t> shape,
                   std::vector<uint32_t> strides, size_t offset) {
  /**
   * Set items is a (non-compact) array
   * 
   * Args:
   *   size: number of elements to write in out array (note that this will note be the same as
   *         out.size, because out is a non-compact subset array);  it _will_ be the same as the 
   *         product of items in shape, but covenient to just pass it here.
   *   val: scalar value to write to
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension of out
   *   strides: strides of the out array
   *   offset: offset of the out array
   */
  /// BEGIN YOUR SOLUTION
  CudaDims dim = CudaOneDim(size);
  ScalarSetitemKernel<<<dim.grid, dim.block>>>(val, out->ptr, size, VecToCuda(shape),
                                               VecToCuda(strides), offset);
  CUDA_CHECK_LAUNCH();
  /// END YOUR SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Elementwise and scalar operations
////////////////////////////////////////////////////////////////////////////////

__global__ void EwiseAddKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size) {
  /// BEGIN YOUR SOLUTION
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] + b[gid];  // grid is rounded up: guard the tail
  /// END YOUR SOLUTION
}

void EwiseAdd(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  /**
   * Add together two CUDA array
   */
  CudaDims dim = CudaOneDim(out->size);
  EwiseAddKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);
}

__global__ void ScalarAddKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  /// BEGIN YOUR SOLUTION
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] + val;
  /// END YOUR SOLUTION
}

void ScalarAdd(const CudaArray& a, scalar_t val, CudaArray* out) {
  /**
   * Add together a CUDA array and a scalar value.
   */
  CudaDims dim = CudaOneDim(out->size);
  ScalarAddKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}



////////////////////////////////////////////////////////////////////////////////
// Matmul operations
////////////////////////////////////////////////////////////////////////////////

// ---- Rung 1: one thread per C[i][j] ------------------------------------------
#define NAIVE_BLOCK 16

__global__ void MatmulKernelNaive(const scalar_t* a, const scalar_t* b, scalar_t* out, uint32_t M,
                                  uint32_t N, uint32_t P) {
  uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;  // x -> columns: coalesced b / out
  uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= P) return;
  scalar_t acc = 0;
  for (uint32_t k = 0; k < N; k++) acc += a[(size_t)row * N + k] * b[(size_t)k * P + col];
  out[(size_t)row * P + col] = acc;
}

// ---- Rungs 2+3: shared-memory block tile + per-thread register tile ----------
// Each block computes an MM_L x MM_L tile of out, marching over N in slices of MM_S.
// Each thread computes an MM_V x MM_V register tile, so a block has (MM_L/MM_V)^2 threads.
// To tune (stretch goal), edit these defaults and re-run `make`. Constraints: MM_L % MM_V == 0,
// (MM_L/MM_V)^2 <= 1024 threads, and (MM_L*MM_S) divisible by the thread count.
#ifndef MM_L
#define MM_L 64
#endif
#ifndef MM_S
#define MM_S 16
#endif
#ifndef MM_V
#define MM_V 4
#endif
#define MM_T (MM_L / MM_V)          // threads per block side
#define MM_THREADS (MM_T * MM_T)    // threads per block
static_assert(MM_L % MM_V == 0, "MM_L must be a multiple of MM_V");
static_assert((MM_L * MM_S) % MM_THREADS == 0, "tile loads must split evenly across threads");

__global__ void __launch_bounds__(MM_THREADS)
MatmulKernelTiled(const scalar_t* __restrict__ a, const scalar_t* __restrict__ b,
                  scalar_t* __restrict__ out, uint32_t M, uint32_t N, uint32_t P) {
  // A slice stored transposed (k-major) so the compute loop reads a contiguous row of it.
  // The +1 pad breaks the 16-way bank conflict the transposed store would otherwise cause.
  __shared__ scalar_t As[MM_S][MM_L + 1];
  __shared__ scalar_t Bs[MM_S][MM_L];

  const int tx = threadIdx.x, ty = threadIdx.y;
  const int tid = ty * MM_T + tx;
  const size_t row0 = (size_t)blockIdx.y * MM_L;
  const size_t col0 = (size_t)blockIdx.x * MM_L;

  // Thread (ty, tx) owns rows ty + i*MM_T and columns tx + j*MM_T of the block tile.
  // Interleaving (instead of a contiguous V x V patch) makes neighbouring threads in a warp
  // touch neighbouring shared-memory banks and neighbouring global addresses on the store.
  scalar_t acc[MM_V][MM_V] = {0};
  scalar_t a_reg[MM_V], b_reg[MM_V];

  for (size_t k0 = 0; k0 < N; k0 += MM_S) {
    // Cooperative, coalesced fetch: consecutive tids read consecutive global addresses.
    // Out-of-range elements are zero-filled so any M, N, P works.
#pragma unroll
    for (int l = 0; l < (MM_L * MM_S) / MM_THREADS; l++) {
      int idx = tid + l * MM_THREADS;
      // A tile: MM_L rows x MM_S cols
      int ar = idx / MM_S, ac = idx % MM_S;
      size_t gr = row0 + ar, gc = k0 + ac;
      As[ac][ar] = (gr < M && gc < N) ? a[gr * N + gc] : 0.0f;
      // B tile: MM_S rows x MM_L cols
      int br = idx / MM_L, bc = idx % MM_L;
      size_t hr = k0 + br, hc = col0 + bc;
      Bs[br][bc] = (hr < N && hc < P) ? b[hr * P + hc] : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < MM_S; k++) {
#pragma unroll
      for (int i = 0; i < MM_V; i++) a_reg[i] = As[k][ty + i * MM_T];
#pragma unroll
      for (int j = 0; j < MM_V; j++) b_reg[j] = Bs[k][tx + j * MM_T];
      // each loaded value is reused MM_V times from registers
#pragma unroll
      for (int i = 0; i < MM_V; i++)
#pragma unroll
        for (int j = 0; j < MM_V; j++) acc[i][j] += a_reg[i] * b_reg[j];
    }
    __syncthreads();  // don't overwrite the tiles while others still read them
  }

#pragma unroll
  for (int i = 0; i < MM_V; i++) {
    size_t r = row0 + ty + i * MM_T;
    if (r >= M) continue;
#pragma unroll
    for (int j = 0; j < MM_V; j++) {
      size_t c = col0 + tx + j * MM_T;
      if (c < P) out[r * P + c] = acc[i][j];
    }
  }
}


void Matmul(const CudaArray& a, const CudaArray& b, CudaArray* out, uint32_t M, uint32_t N,
            uint32_t P) {
  /**
   * Multiply two (compact) matrices into an output (also comapct) matrix.  You will want to look
   * at the lecture and notes on GPU-based linear algebra to see how to do this.  Since ultimately
   * mugrade is just evaluating correctness, you _can_ implement a version that simply parallelizes
   * over (i,j) entries in the output array.  However, to really get the full benefit of this
   * problem, we would encourage you to use cooperative fetching, shared memory register tiling, 
   * and other ideas covered in the class notes.  Note that unlike the tiled matmul function in
   * the CPU backend, here you should implement a single function that works across all size
   * matrices, whether or not they are a multiple of a tile size.  As with previous CUDA
   * implementations, this function here will largely just set up the kernel call, and you should
   * implement the logic in a separate MatmulKernel() call.
   * 
   *
   * Args:
   *   a: compact 2D array of size m x n
   *   b: comapct 2D array of size n x p
   *   out: compact 2D array of size m x p to write the output to
   *   M: rows of a / out
   *   N: columns of a / rows of b
   *   P: columns of b / out
   */

  /// BEGIN YOUR SOLUTION
  // Set NEEDLE_MATMUL_NAIVE=1 in the environment to time rung 1 without rebuilding.
  static const bool use_naive = [] {
    const char* e = std::getenv("NEEDLE_MATMUL_NAIVE");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();

  if (use_naive) {
    dim3 block(NAIVE_BLOCK, NAIVE_BLOCK);
    dim3 grid((P + NAIVE_BLOCK - 1) / NAIVE_BLOCK, (M + NAIVE_BLOCK - 1) / NAIVE_BLOCK);
    MatmulKernelNaive<<<grid, block>>>(a.ptr, b.ptr, out->ptr, M, N, P);
  } else {
    dim3 block(MM_T, MM_T);
    dim3 grid((P + MM_L - 1) / MM_L, (M + MM_L - 1) / MM_L);
    MatmulKernelTiled<<<grid, block>>>(a.ptr, b.ptr, out->ptr, M, N, P);
  }
  CUDA_CHECK_LAUNCH();
  /// END YOUR SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Max and sum reductions
////////////////////////////////////////////////////////////////////////////////

__global__ void ReduceMaxKernel(const scalar_t* a, scalar_t* out, size_t size, size_t reduce_size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) {
    scalar_t max_elem = a[gid * reduce_size];
    for (size_t i = 1; i < reduce_size; i++) {
      if (a[gid * reduce_size + i] > max_elem) max_elem = a[gid * reduce_size + i];
    }
    out[gid] = max_elem;
  }
}

void ReduceMax(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking maximum over `reduce_size` contiguous blocks.  Even though it is inefficient,
   * for simplicity you can perform each reduction in a single CUDA thread.
   * 
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  CudaDims dim = CudaOneDim(out->size);
  ReduceMaxKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, reduce_size);
}


__global__ void ReduceSumKernel(const scalar_t* a, scalar_t* out, size_t size, size_t reduce_size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) {
    out[gid] = 0;
    for (size_t i = 0; i < reduce_size; i++) {
      out[gid] += a[gid * reduce_size + i];
    }
  }
}

void ReduceSum(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking summation over `reduce_size` contiguous blocks.  Again, for simplicity you 
   * can perform each reduction in a single CUDA thread.
   * 
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  CudaDims dim = CudaOneDim(out->size);
  ReduceSumKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, reduce_size);
}

}  // namespace cuda
}  // namespace needle

PYBIND11_MODULE(ndarray_backend_cuda, m) {
  namespace py = pybind11;
  using namespace needle;
  using namespace cuda;

  m.attr("__device_name__") = "cuda";
  m.attr("__tile_size__") = TILE;

  py::class_<CudaArray>(m, "Array")
      .def(py::init<size_t>(), py::return_value_policy::take_ownership)
      .def_readonly("size", &CudaArray::size)
      .def("ptr", &CudaArray::ptr_as_int);

  // return numpy array, copying from CPU
  m.def("to_numpy", [](const CudaArray& a, std::vector<size_t> shape, std::vector<size_t> strides,
                       size_t offset) {
    std::vector<size_t> numpy_strides = strides;
    std::transform(numpy_strides.begin(), numpy_strides.end(), numpy_strides.begin(),
                   [](size_t& c) { return c * ELEM_SIZE; });

    // copy memory to host
    scalar_t* host_ptr = (scalar_t*)std::malloc(a.size * ELEM_SIZE);
    if (host_ptr == 0) throw std::bad_alloc();
    cudaError_t err = cudaMemcpy(host_ptr, a.ptr, a.size * ELEM_SIZE, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));

    // return numpy array
    py::capsule deallocate_buffer(host_ptr, [](void* p) { free(p); });
    return py::array_t<scalar_t>(shape, numpy_strides, host_ptr + offset, deallocate_buffer);
  });

  // copy numpy array to GPU
  m.def("from_numpy", [](py::array_t<scalar_t> a, CudaArray* out) {
    cudaError_t err =
        cudaMemcpy(out->ptr, a.request().ptr, out->size * ELEM_SIZE, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  });

  m.def("fill", Fill);
  m.def("compact", Compact);
  m.def("ewise_setitem", EwiseSetitem);
  m.def("scalar_setitem", ScalarSetitem);
  m.def("ewise_add", EwiseAdd);
  m.def("scalar_add", ScalarAdd);

  m.def("matmul", Matmul);

  m.def("reduce_max", ReduceMax);
  m.def("reduce_sum", ReduceSum);
}
