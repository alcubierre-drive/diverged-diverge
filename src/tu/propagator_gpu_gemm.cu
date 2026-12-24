/* Copyright (C) 2026 Jonas B. Profe, Lennart Klebl; GPLv3+ (LICENSE.md) */

// GPU version of tu_fft_algorithm_gemm (see propagator_cpu_gemm.c) for the
// reduced TU loop. For every task (c1,c2,D) we need (s = +1/-1 for pp/ph)
//      L(r) = sum_{R: R mod nk = r} [ X1_c1(sR+D) Y1_c2(R) + X2_c1(sR+D) Y2_c2(R) ],
// followed by an FFT of the coarse r. Substituting x = sR + D =: r' + nk·F' gives
//      C_r'[c1,c2] = sum_F' X_c1(r' + nk·F') Y_c2( s(r' + nk·F' - D) ),
// where r = s(r'-D) mod nk. X is thus used *in place*, and as it does not depend on
// D, there is a single GEMM for each 'slot' r': its rows are the c1, its columns all
// (D,c2). Only the Y_c2 must be shifted/reflected into a buffer. Without the
// substitution, the slot is r itself, Y is used in place and X_c1(sR+D) goes to the
// buffer. We buffer whatever has fewer columns. This matters for multiple
// devices/ranks, because their tasks are distributed along c1. The Green's functions
// are kept as [r][c][F] on the device.
//
// Tasks are the same flat indices as in *_bubble_momenta_handler_fft_red(), i.e.,
// each device (and MPI rank) works on whatever _off_prop/_tasks_prop contain.

#define EIGEN_NO_CUDA

#include "propagator_details.h"
#include "cuda_init.h"

#include <cuComplex.h>
#include <algorithm>
#include <vector>

// size of the batched FFT buffer
static const index_t FFT_BUFFER_BYTES = 64l<<20;

typedef struct { int nk[3], nkf[3]; int sigma; } gemm_mesh_t;

// position of a task's C matrix elements: C[base + slot*stride], slot = sigma*r + d
typedef struct { index_t base, stride; int d[3]; int sigma; } gemm_gather_t;

// c1: component used in place, c2: component that is buffered (swapped if swap)
typedef struct { int d[3]; int c1, c2; index_t loop_idx; } gemm_task_t;

// buffered component c, shifted by e
typedef struct { int c, e[3]; } gemm_col_t;

// single GEMM (per slot): contiguous rows c1 and a contiguous subset of the columns
typedef struct {
    index_t row, nrow, col, ncol;
    index_t task_beg, task_end;
} gemm_panel_t;

struct gemm_plan_t {
    bool valid = false;
    index_t off = -1, ntasks = -1;
    std::vector<gemm_panel_t> panels;
    std::vector<index_t> loop_idx; // of the tasks in panel order
    gemm_col_t* cols = NULL; // device: components in the buffer
    gemm_gather_t* gather = NULL; // device: (ntasks,)
};

struct gemm_dev_t {
    bool valid = false;
    index_t my_nk = -1;
    index_t budget = 0; // for Ybuf and Cbuf, in units of cuDoubleComplex
    index_t nfft = 0;
    index_t Ysz = 0, Csz = 0;
    cuDoubleComplex *Ybuf = NULL, *Cbuf = NULL, *fft = NULL, *res = NULL;
    cuDoubleComplex *res_host = NULL;
    cufftHandle fft_plan;
    gemm_plan_t plan[2]; // [pp]
};

struct tu_loop_gemm_gpu_t { gemm_dev_t dev[32]; };

// precision of the GEMMs. Everything else, i.e., Green's functions on the host, the
// sum of the two terms, and the FFTs, is always FP64.
typedef enum {
    GEMM_FP64 = 0,
    GEMM_FP48 = 1, // double-single: two floats per number, errors ~1e-14
    GEMM_FP32 = 2, // errors ~1e-6, never chosen automatically
    GEMM_PRECISION_COUNT
} gemm_precision_t;

// a gemm_precision_t, everything else means automatic: GEMM_FP48 on devices with slow
// FP64 (consumer/A40/L40/...) and GEMM_FP64 on all others
static int gemm_precision = -1;
void tu_loop_gemm_gpu_set_precision( int precision ) { gemm_precision = precision; }

static gemm_precision_t gemm_choose_precision( int dev ) {
    if (gemm_precision >= 0 && gemm_precision < GEMM_PRECISION_COUNT)
        return (gemm_precision_t)gemm_precision;
    int ratio = 2; // FP32/FP64 performance
    CUDA_CHECK( cudaDeviceGetAttribute( &ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev ) );
    return ratio > 8 ? GEMM_FP48 : GEMM_FP64;
}

enum { T_PLAN=0, T_GF, T_FILL_Y, T_GEMM, T_FFT, T_OUTPUT, T_COUNT };

#ifdef TU_LOOP_GPU_TIMING
static const char* const gemm_precision_names[GEMM_PRECISION_COUNT] = { "FP64", "FP48", "FP32" };

// time per phase, synchronizes after each
struct gemm_timer_t {
    cudaStream_t stream;
    double last, t[T_COUNT];
    gemm_timer_t( cudaStream_t stream_ ) : stream( stream_ ), last( diverge_mpi_wtime() ), t() {}
    void lap( int phase ) {
        CUDA_CHECK( cudaStreamSynchronize( stream ) );
        const double now = diverge_mpi_wtime();
        t[phase] += now - last;
        last = now;
    }
    void print( int dev, bool pp, gemm_precision_t prec ) const {
        double total = 0.0;
        for (int i=0; i<T_COUNT; ++i) total += t[i];
        mpi_tim_printf( "loop[gemm] GPU %d %s %s: plan:%7.3fs GF:%7.3fs fill:%7.3fs gemm:%7.3fs "
                "fft:%7.3fs out:%7.3fs tot:%7.3fs\n", dev, pp ? "pp" : "ph", gemm_precision_names[prec],
                t[T_PLAN], t[T_GF], t[T_FILL_Y], t[T_GEMM], t[T_FFT], t[T_OUTPUT], total );
    }
};
#else // TU_LOOP_GPU_TIMING
struct gemm_timer_t {
    gemm_timer_t( cudaStream_t ) {}
    void lap( int ) {}
    void print( int, bool, gemm_precision_t ) const {}
};
#endif // TU_LOOP_GPU_TIMING

/* ======= *
 * kernels *
 * ======= */

static inline __device__ int posmod_dev( int a, int b ) {
    int m = a % b;
    return m < 0 ? m + b : m;
}

// Arithmetics for each gemm_precision_t: how complex numbers are stored on the device
// (cplx), and an accumulator for real numbers, s += x*y (or -= if NEG).
struct acc_fp64 {
    typedef double real;
    typedef cuDoubleComplex cplx;
    double s;
    static __device__ __forceinline__ cplx store( const cuDoubleComplex z ) { return z; }
    static __device__ __forceinline__ real re( const cplx& z ) { return z.x; }
    static __device__ __forceinline__ real im( const cplx& z ) { return z.y; }
    __device__ __forceinline__ void zero() { s = 0.0; }
    template<bool NEG> __device__ __forceinline__ void fma_( const real x, const real y ) {
        s = fma( NEG ? -x : x, y, s );
    }
    __device__ __forceinline__ void warp_sum() {
        #pragma unroll
        for (int d=16; d>0; d/=2) s += __shfl_down_sync( 0xffffffff, s, d );
    }
    __device__ __forceinline__ acc_fp64 lane0() const {
        acc_fp64 a; a.s = __shfl_sync( 0xffffffff, s, 0 ); return a;
    }
    __device__ __forceinline__ double get() const { return s; }
};

struct acc_fp32 {
    typedef float real;
    typedef cuFloatComplex cplx;
    float s;
    static __device__ __forceinline__ cplx store( const cuDoubleComplex z ) { return cuComplexDoubleToFloat( z ); }
    static __device__ __forceinline__ real re( const cplx& z ) { return z.x; }
    static __device__ __forceinline__ real im( const cplx& z ) { return z.y; }
    __device__ __forceinline__ void zero() { s = 0.0f; }
    template<bool NEG> __device__ __forceinline__ void fma_( const real x, const real y ) {
        s = __fmaf_rn( NEG ? -x : x, y, s );
    }
    __device__ __forceinline__ void warp_sum() {
        #pragma unroll
        for (int d=16; d>0; d/=2) s += __shfl_down_sync( 0xffffffff, s, d );
    }
    __device__ __forceinline__ acc_fp32 lane0() const {
        acc_fp32 a; a.s = __shfl_sync( 0xffffffff, s, 0 ); return a;
    }
    __device__ __forceinline__ double get() const { return (double)s; }
};

// x = hi + lo with floats, i.e., about 48 bits, stored as {re.hi, re.lo, im.hi, im.lo}.
// Compensated dot product in FP32: the product is exact up to lo*lo, the rounding
// errors of the sum are collected in c. The intrinsics keep the compiler from
// 'simplifying' the error terms.
typedef struct { float hi, lo; } ds_t;
struct acc_fp48 {
    typedef ds_t real;
    typedef float4 cplx;
    float s, c;
    static __device__ __forceinline__ cplx store( const cuDoubleComplex z ) {
        cplx v;
        v.x = (float)z.x; v.y = (float)(z.x - (double)v.x);
        v.z = (float)z.y; v.w = (float)(z.y - (double)v.z);
        return v;
    }
    static __device__ __forceinline__ real re( const cplx& z ) { ds_t a; a.hi = z.x; a.lo = z.y; return a; }
    static __device__ __forceinline__ real im( const cplx& z ) { ds_t a; a.hi = z.z; a.lo = z.w; return a; }
    __device__ __forceinline__ void zero() { s = c = 0.0f; }
    __device__ __forceinline__ void add( const float p, const float e ) {
        const float t = __fadd_rn( s, p );
        const float b = __fsub_rn( t, s );
        const float err = __fadd_rn( __fsub_rn( s, __fsub_rn( t, b ) ), __fsub_rn( p, b ) );
        c = __fadd_rn( c, __fadd_rn( err, e ) );
        s = t;
    }
    template<bool NEG> __device__ __forceinline__ void fma_( const real x, const real y ) {
        const float xh = NEG ? -x.hi : x.hi, xl = NEG ? -x.lo : x.lo;
        const float p = __fmul_rn( xh, y.hi );
        float e = __fmaf_rn( xh, y.hi, -p );
        e = __fmaf_rn( xh, y.lo, e );
        e = __fmaf_rn( xl, y.hi, e );
        add( p, e );
    }
    __device__ __forceinline__ void warp_sum() {
        #pragma unroll
        for (int d=16; d>0; d/=2) {
            const float os = __shfl_down_sync( 0xffffffff, s, d ),
                        oc = __shfl_down_sync( 0xffffffff, c, d );
            // lanes >= 32-d get their own value back, but do not contribute to lane 0
            add( os, oc );
        }
    }
    __device__ __forceinline__ acc_fp48 lane0() const {
        acc_fp48 a;
        a.s = __shfl_sync( 0xffffffff, s, 0 );
        a.c = __shfl_sync( 0xffffffff, c, 0 );
        return a;
    }
    __device__ __forceinline__ double get() const { return (double)s + (double)c; }
};

// [k] -> [r][c][F] for a single component c
template<typename acc_t>
__global__ void gemm_gf_layout( typename acc_t::cplx* __restrict__ const G,
        const cuDoubleComplex* __restrict__ const in, const int c, const int nb2,
        const index_t nktot, const gemm_mesh_t m ) {
    const index_t k = (index_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nktot) return;
    const int Ny = m.nk[1]*m.nkf[1], Nz = m.nk[2]*m.nkf[2];
    int rem = (int)k;
    const int z = rem % Nz; rem /= Nz;
    const int y = rem % Ny, x = rem / Ny;
    const int r = z%m.nk[2] + m.nk[2]*(y%m.nk[1] + m.nk[1]*(x%m.nk[0]));
    const int F = z/m.nk[2] + m.nkf[2]*(y/m.nk[1] + m.nkf[1]*(x/m.nk[0]));
    const index_t nF = m.nkf[0]*m.nkf[1]*m.nkf[2];
    G[((index_t)r*nb2 + c)*nF + F] = acc_t::store( in[k] );
}

// Y[slot][col][F'] = G_c( s(slot + nk·F') + e ), {c,e} = cols[col], one block per (slot,col)
template<typename cplx>
__global__ void gemm_fill_Y( cplx* __restrict__ const Y, const cplx* __restrict__ const G,
        const gemm_col_t* __restrict__ const cols, const int ncol, const int slot0, const int nb2,
        const gemm_mesh_t m ) {
    const int slot = slot0 + blockIdx.x/ncol, col = blockIdx.x%ncol;
    const int rp[3] = { slot/(m.nk[1]*m.nk[2]), (slot/m.nk[2])%m.nk[1], slot%m.nk[2] };
    const gemm_col_t cl = cols[col];
    int r[3], c[3];
    for (int i=0; i<3; ++i) {
        const int u = m.sigma*rp[i] + cl.e[i];
        r[i] = posmod_dev( u, m.nk[i] );
        c[i] = (u - r[i])/m.nk[i];
    }
    const index_t nF = m.nkf[0]*m.nkf[1]*m.nkf[2];
    const index_t rr = r[2] + m.nk[2]*(r[1] + m.nk[1]*r[0]);
    const cplx* __restrict__ const src = G + (rr*nb2 + cl.c)*nF;
    cplx* __restrict__ const dst = Y + (index_t)blockIdx.x*nF;
    for (int F=threadIdx.x; F<nF; F+=blockDim.x) {
        const int Fz = posmod_dev( c[2] + m.sigma*(F%m.nkf[2]), m.nkf[2] ),
                  Fy = posmod_dev( c[1] + m.sigma*((F/m.nkf[2])%m.nkf[1]), m.nkf[1] ),
                  Fx = posmod_dev( c[0] + m.sigma*(F/(m.nkf[2]*m.nkf[1])), m.nkf[0] );
        dst[F] = src[Fz + m.nkf[2]*(Fy + m.nkf[1]*Fx)];
    }
}

// C[slot] = X[slot]^T Y[slot] (+ C[slot]). Our matrices have few rows, which cuBLAS
// does not like (about half as fast in FP64). Each block (= one warp) does a TILE x TILE
// part of C for a single slot, its threads share the F sum.
#define TILE 4
#define SMALL_THREADS 32
template<typename acc_t>
__global__ void gemm_small( cuDoubleComplex* __restrict__ const C,
        const typename acc_t::cplx* __restrict__ const X, const typename acc_t::cplx* __restrict__ const Y,
        const int nrow, const int ncol, const int nF, const index_t strideX,
        const index_t strideY, const bool accumulate ) {
    typedef typename acc_t::cplx cplx;
    typedef typename acc_t::real real;
    const int nrt = (nrow+TILE-1)/TILE, nct = (ncol+TILE-1)/TILE;
    const int row0 = (blockIdx.x%nrt)*TILE, col0 = ((blockIdx.x/nrt)%nct)*TILE;
    const index_t slot = blockIdx.x/(nrt*nct);

    // tiles that stick out repeat the last row/column, those are not stored
    const cplx *x[TILE], *y[TILE];
    #pragma unroll
    for (int i=0; i<TILE; ++i) {
        x[i] = X + slot*strideX + (index_t)(row0+i < nrow ? row0+i : nrow-1)*nF;
        y[i] = Y + slot*strideY + (index_t)(col0+i < ncol ? col0+i : ncol-1)*nF;
    }
    acc_t re[TILE*TILE], im[TILE*TILE];
    #pragma unroll
    for (int i=0; i<TILE*TILE; ++i) re[i].zero(), im[i].zero();
    for (int F=threadIdx.x; F<nF; F+=SMALL_THREADS) {
        cplx a[TILE], b[TILE];
        #pragma unroll
        for (int i=0; i<TILE; ++i) a[i] = x[i][F], b[i] = y[i][F];
        #pragma unroll
        for (int j=0; j<TILE; ++j) {
            const real bx = acc_t::re( b[j] ), by = acc_t::im( b[j] );
            #pragma unroll
            for (int i=0; i<TILE; ++i) {
                const real ax = acc_t::re( a[i] ), ay = acc_t::im( a[i] );
                re[i+TILE*j].template fma_<false>( ax, bx );
                re[i+TILE*j].template fma_<true>( ay, by );
                im[i+TILE*j].template fma_<false>( ax, by );
                im[i+TILE*j].template fma_<false>( ay, bx );
            }
        }
    }
    // sum in lane 0, then give one matrix element to each of the lanes
    acc_t mre, mim;
    mre.zero(), mim.zero();
    #pragma unroll
    for (int i=0; i<TILE*TILE; ++i) {
        re[i].warp_sum();
        im[i].warp_sum();
        const acc_t sre = re[i].lane0(), sim = im[i].lane0();
        if ((int)threadIdx.x == i) mre = sre, mim = sim;
    }
    if (threadIdx.x >= TILE*TILE) return;
    const int i = threadIdx.x%TILE, j = threadIdx.x/TILE;
    if (row0+i >= nrow || col0+j >= ncol) return;
    const cuDoubleComplex sum = make_cuDoubleComplex( mre.get(), mim.get() );
    cuDoubleComplex* const dst = C + slot*nrow*ncol + (row0+i) + (index_t)nrow*(col0+j);
    *dst = accumulate ? cuCadd( *dst, sum ) : sum;
}

// fft[task][r] = C[slot(r)]; one block per task
__global__ void gemm_gather_C( cuDoubleComplex* __restrict__ const fft,
        const cuDoubleComplex* __restrict__ const C,
        const gemm_gather_t* __restrict__ const tasks, const gemm_mesh_t m ) {
    const gemm_gather_t t = tasks[blockIdx.x];
    const int nkc = m.nk[0]*m.nk[1]*m.nk[2];
    cuDoubleComplex* __restrict__ const dst = fft + (index_t)blockIdx.x*nkc;
    for (int r=threadIdx.x; r<nkc; r+=blockDim.x) {
        const int sx = posmod_dev( t.sigma*(r/(m.nk[1]*m.nk[2])) + t.d[0], m.nk[0] ),
                  sy = posmod_dev( t.sigma*((r/m.nk[2])%m.nk[1]) + t.d[1], m.nk[1] ),
                  sz = posmod_dev( t.sigma*(r%m.nk[2]) + t.d[2], m.nk[2] );
        dst[r] = C[t.base + (index_t)(sz + m.nk[2]*(sy + m.nk[1]*sx))*t.stride];
    }
}

// pick the my_nk momenta; one block per task
__global__ void gemm_pick_q( cuDoubleComplex* __restrict__ const res,
        const cuDoubleComplex* __restrict__ const fft, const index_t* __restrict__ const c2c,
        const index_t my_nk, const index_t nkc ) {
    for (index_t q=threadIdx.x; q<my_nk; q+=blockDim.x)
        res[blockIdx.x*my_nk + q] = fft[blockIdx.x*nkc + c2c[q]];
}

/* ===== *
 * setup *
 * ===== */

static void gemm_plan_clear( gemm_plan_t* p ) {
    if (p->cols) CUDA_CHECK( cudaFree( p->cols ) );
    if (p->gather) CUDA_CHECK( cudaFree( p->gather ) );
    *p = gemm_plan_t();
}

static void gemm_dev_clear( gemm_dev_t* g ) {
    if (!g->valid) return;
    for (int i=0; i<2; ++i) gemm_plan_clear( g->plan+i );
    if (g->Ybuf) CUDA_CHECK( cudaFree( g->Ybuf ) );
    if (g->Cbuf) CUDA_CHECK( cudaFree( g->Cbuf ) );
    CUDA_CHECK( cudaFree( g->fft ) );
    CUDA_CHECK( cudaFree( g->res ) );
    CUDA_CHECK( cudaFreeHost( g->res_host ) );
    CUFFT_CHECK( cufftDestroy( g->fft_plan ) );
    *g = gemm_dev_t();
}

void tu_loop_gemm_gpu_free( cuda_prop_descr_t* cp ) {
    if (!cp->gemm_state) return;
    for (int dev=0; dev<tu_gpu_info().tu_num_of_devices; ++dev) {
        CUDA_CHECK( cudaSetDevice( dev ) );
        gemm_dev_clear( cp->gemm_state->dev + dev );
    }
    CUDA_CHECK( cudaSetDevice( 0 ) );
    delete cp->gemm_state;
    cp->gemm_state = NULL;
}

static void gemm_dev_init( gemm_dev_t* g, const cuda_prop_descr_t* cp, index_t ntasks,
        index_t my_nk, cudaStream_t stream ) {
    const index_t nkc = cp->dims_coarse[0]*cp->dims_coarse[1]*cp->dims_coarse[2];
    g->my_nk = my_nk;
    g->nfft = MAX( 1, MIN( ntasks, FFT_BUFFER_BYTES/(index_t)(nkc*sizeof(cuDoubleComplex)) ) );
    CUDA_CHECK( cudaMalloc( (void**)&g->fft, g->nfft*nkc*sizeof(cuDoubleComplex) ) );
    CUDA_CHECK( cudaMalloc( (void**)&g->res, g->nfft*my_nk*sizeof(cuDoubleComplex) ) );
    CUDA_CHECK( cudaMallocHost( (void**)&g->res_host, g->nfft*my_nk*sizeof(cuDoubleComplex) ) );
    int dims[3] = { (int)cp->dims_coarse[0], (int)cp->dims_coarse[1], (int)cp->dims_coarse[2] };
    CUFFT_CHECK( cufftPlanMany( &g->fft_plan, 3, dims, NULL, 1, (int)nkc, NULL, 1, (int)nkc,
                CUFFT_Z2Z, (int)g->nfft ) );
    CUFFT_CHECK( cufftSetStream( g->fft_plan, stream ) );
    // leave some room for others (solvers in the postprocessing, other ranks)
    size_t avail = 0, total = 0;
    CUDA_CHECK( cudaMemGetInfo( &avail, &total ) );
    const double limit = cp->loop_gemm_mem_GiB > 0 ? cp->loop_gemm_mem_GiB : 4.0;
    g->budget = (index_t)(MIN( limit*(double)(1l<<30), 0.5*(double)avail ) / sizeof(cuDoubleComplex));
    g->valid = true;
}

static void gemm_buffer_reserve( cuDoubleComplex** buf, index_t* cap, index_t sz ) {
    if (*cap >= sz) return;
    if (*buf) CUDA_CHECK( cudaFree( *buf ) );
    CUDA_CHECK( cudaMalloc( (void**)buf, sz*sizeof(cuDoubleComplex) ) );
    *cap = sz;
}

static bool gemm_task_less( const gemm_task_t& a, const gemm_task_t& b ) {
    for (int i=0; i<3; ++i) if (a.d[i] != b.d[i]) return a.d[i] < b.d[i];
    return a.c1 != b.c1 ? a.c1 < b.c1 : a.c2 < b.c2;
}

static void gemm_plan_init( gemm_dev_t* g, gemm_plan_t* p, std::vector<gemm_task_t>& tasks,
        index_t off, index_t nkc, index_t nF, int dev, bool pp ) {
    gemm_plan_clear( p );
    p->off = off, p->ntasks = tasks.size();

    // which side needs fewer columns in the buffer?
    std::vector<gemm_col_t> cols;
    bool swap = false;
    for (int sw=0; sw<2; ++sw) {
        std::vector<gemm_col_t> v;
        for (const gemm_task_t& t: tasks)
            v.push_back( (gemm_col_t){ sw ? t.c1 : t.c2, { t.d[0], t.d[1], t.d[2] } } );
        auto less = []( const gemm_col_t& a, const gemm_col_t& b ) {
            for (int i=0; i<3; ++i) if (a.e[i] != b.e[i]) return a.e[i] < b.e[i];
            return a.c < b.c;
        };
        auto same = []( const gemm_col_t& a, const gemm_col_t& b ) {
            return a.c == b.c && a.e[0] == b.e[0] && a.e[1] == b.e[1] && a.e[2] == b.e[2];
        };
        std::sort( v.begin(), v.end(), less );
        v.erase( std::unique( v.begin(), v.end(), same ), v.end() );
        if (!sw || v.size() < cols.size()) cols = v, swap = sw;
    }
    if (swap) for (gemm_task_t& t: tasks) std::swap( t.c1, t.c2 );
    std::sort( tasks.begin(), tasks.end(), gemm_task_less );

    // tasks are sorted by D, so the column search can start at the current D
    index_t row0 = tasks[0].c1, row1 = row0+1;
    std::vector<index_t> col( p->ntasks );
    for (index_t i=0, cD=0; i<p->ntasks; ++i) {
        const gemm_task_t& t = tasks[i];
        while (memcmp( cols[cD].e, t.d, sizeof(t.d) )) cD++;
        for (col[i]=cD; cols[col[i]].c != t.c2; ) col[i]++;
        row0 = MIN( row0, t.c1 ), row1 = MAX( row1, t.c1+1 );
    }

    const index_t ncols = cols.size(), nrows = row1-row0;
    gemm_buffer_reserve( &g->Ybuf, &g->Ysz, MAX( nF,  MIN( ncols*nF*nkc,    g->budget/2 ) ) );
    gemm_buffer_reserve( &g->Cbuf, &g->Csz, MAX( nkc, MIN( ncols*nrows*nkc, g->budget/2 ) ) );
    const index_t max_elem = g->Csz/nkc;
    const index_t row_block = MIN( nrows, max_elem ),
                  col_block = MIN( ncols, MIN( max_elem/row_block, g->Ysz/nF ) );
    const index_t nrb = (nrows+row_block-1)/row_block, ncb = (ncols+col_block-1)/col_block;
    std::vector<std::vector<index_t>> block( nrb*ncb );
    for (index_t i=0; i<p->ntasks; ++i)
        block[(tasks[i].c1-row0)/row_block*ncb + col[i]/col_block].push_back( i );

    const int sigma = pp ? 1 : -1;
    std::vector<gemm_gather_t> gather;
    index_t work = 0;
    for (index_t b=0; b<nrb*ncb; ++b) {
        if (block[b].empty()) continue;
        const index_t r0 = row0 + (b/ncb)*row_block, nr = MIN( row_block, row1-r0 );
        const index_t c0 = (b%ncb)*col_block, nc = MIN( col_block, ncols-c0 );
        p->panels.push_back( (gemm_panel_t){ r0, nr, c0, nc, (index_t)gather.size(),
                (index_t)(gather.size()+block[b].size()) } );
        for (index_t i: block[b]) {
            const int* const d = tasks[i].d;
            gemm_gather_t ga = { (tasks[i].c1-r0) + nr*(col[i]-c0), nr*nc,
                { swap ? 0 : d[0], swap ? 0 : d[1], swap ? 0 : d[2] }, swap ? 1 : sigma };
            gather.push_back( ga );
            p->loop_idx.push_back( tasks[i].loop_idx );
        }
        work += nr*nc;
    }
    // D -> shift
    for (gemm_col_t& c: cols) for (int x=0; x<3; ++x) c.e[x] *= swap ? 1 : -sigma;
    CUDA_CHECK( cudaMalloc( (void**)&p->cols, cols.size()*sizeof(gemm_col_t) ) );
    CUDA_CHECK( cudaMemcpy( p->cols, cols.data(), cols.size()*sizeof(gemm_col_t), cudaMemcpyHostToDevice ) );
    CUDA_CHECK( cudaMalloc( (void**)&p->gather, gather.size()*sizeof(gemm_gather_t) ) );
    CUDA_CHECK( cudaMemcpy( p->gather, gather.data(), gather.size()*sizeof(gemm_gather_t),
                cudaMemcpyHostToDevice ) );
    p->valid = true;
    mpi_vrb_printf( "TU:prop GPU %d: %s gemm loop, %li tasks, %li×%li GEMM in %li panels, "
            "fill %.2f, buffers %.2fGiB\n", dev, pp ? "pp" : "ph", (long)p->ntasks,
            (long)nrows, (long)ncols, (long)p->panels.size(), (double)p->ntasks/(double)work,
            (double)((g->Ysz+g->Csz)*sizeof(cuDoubleComplex))/(double)(1l<<30) );
}

/* ==== *
 * loop *
 * ==== */

// flat index -> task as in {pp,ph}_bubble_momenta_handler_fft_red
static std::vector<gemm_task_t> gemm_decode_tasks( bool pp, index_t off, index_t ntasks, index_t n_orb,
        index_t n_orbff, index_t n_spin, const index_t* mi_to_ofrom, const index_t* mi_to_oto,
        const index_t* mi_to_R, const index_t* umi_l, const index_t* umi_r, index_t n_unique_pairs ) {
    std::vector<gemm_task_t> tasks( ntasks );
    const index_t nsq = POW2(n_spin);
    for (index_t i=0; i<ntasks; ++i) {
        index_t rem = off + i;
        const index_t m = rem % n_unique_pairs; rem /= n_unique_pairs;
        const index_t s1 = rem % n_spin; rem /= n_spin;
        const index_t sa = rem % n_spin; rem /= n_spin;
        const index_t sb = rem % n_spin;
        const index_t s4 = rem / n_spin;
        const index_t s2 = pp ? sa : sb, s3 = pp ? sb : sa;
        const index_t mo1 = umi_l[m], mo3 = umi_r[m];
        const index_t o2 = pp ? mi_to_oto[mo1] : mi_to_oto[mo3],
                      o4 = pp ? mi_to_oto[mo3] : mi_to_oto[mo1];
        gemm_task_t* t = tasks.data()+i;
        for (int x=0; x<3; ++x) t->d[x] = (int)(mi_to_R[3*mo3+x] - mi_to_R[3*mo1+x]);
        t->c1 = (int)(mi_to_ofrom[mo1]+n_orb*(s1+n_spin*(mi_to_ofrom[mo3]+n_orb*s3)));
        t->c2 = (int)(o2+n_orb*(s2+n_spin*(o4+n_orb*s4)));
        t->loop_idx = pp ?
            mo1+n_orbff*(s1+s2*n_spin+nsq*(mo3+n_orbff*(s3+s4*n_spin))) :
            mo1+n_orbff*(s1+s4*n_spin+nsq*(mo3+n_orbff*(s3+s2*n_spin)));
    }
    return tasks;
}

// everything a device needs to know about the loop
typedef struct {
    bool pp;
    gemm_mesh_t mesh;
    index_t nkc, nF, nb2, nktot, my_nk; // nb2: number of components of the GF
    const complex128_t* GF[2];
    const index_t* c2c_map;
    complex128_t* L;
} gemm_loop_t;

template<typename acc_t>
static void gemm_loop_device( const gemm_loop_t* l, cuda_prop_descr_t* cp, gemm_dev_t* g, int dev,
        cudaStream_t stream, gemm_timer_t* timer ) {
    typedef typename acc_t::cplx cplx;
    const gemm_plan_t* const p = g->plan + (l->pp ? 1 : 0);
    const gemm_mesh_t mesh = l->mesh;
    const index_t nkc = l->nkc, nF = l->nF, nb2 = l->nb2, nktot = l->nktot, my_nk = l->my_nk;
    const dim3 threads( 256, 1, 1 ), warp( SMALL_THREADS, 1, 1 );

    // upload & change layout component by component, buf_GG is the scratch space
    CUDA_CHECK( cudaMemcpyAsync( cp->c_to_c_q[dev], l->c2c_map, sizeof(index_t)*my_nk,
                cudaMemcpyHostToDevice, stream ) );
    cplx* const G[2] = { (cplx*)cp->GF_fft[dev], (cplx*)cp->GF_fft_conj[dev] };
    const dim3 gf_blocks( (unsigned)((nktot+255)/256), 1, 1 );
    for (int a=0; a<2; ++a)
    for (index_t c=0; c<nb2; ++c) {
        CUDA_CHECK( cudaMemcpyAsync( cp->buf_GG[dev], l->GF[a]+c*nktot,
                    nktot*sizeof(cuDoubleComplex), cudaMemcpyHostToDevice, stream ) );
        gemm_gf_layout<acc_t><<<gf_blocks, threads, 0, stream>>>( G[a], cp->buf_GG[dev], (int)c,
                (int)nb2, nktot, mesh );
    }
    timer->lap( T_GF );

    index_t nbuf = 0, done = 0; // tasks waiting in g->fft, tasks written to L
    auto flush = [&]() {
        if (!nbuf) return;
        CUFFT_CHECK( cufftExecZ2Z( g->fft_plan, g->fft, g->fft, l->pp ? CUFFT_FORWARD : CUFFT_INVERSE ) );
        const dim3 blocks( (unsigned)nbuf, 1, 1 );
        gemm_pick_q<<<blocks, threads, 0, stream>>>( g->res, g->fft, cp->c_to_c_q[dev], my_nk, nkc );
        timer->lap( T_FFT );
        CUDA_CHECK( cudaMemcpyAsync( g->res_host, g->res, nbuf*my_nk*sizeof(cuDoubleComplex),
                    cudaMemcpyDeviceToHost, stream ) );
        CUDA_CHECK( cudaStreamSynchronize( stream ) );
        for (index_t i=0; i<nbuf; ++i)
            memcpy( (void*)(l->L + p->loop_idx[done+i]*my_nk), g->res_host + i*my_nk,
                    my_nk*sizeof(complex128_t) );
        timer->lap( T_OUTPUT );
        done += nbuf;
        nbuf = 0;
    };

    cplx* const Ybuf = (cplx*)g->Ybuf;
    const index_t Ysz = g->Ysz*sizeof(cuDoubleComplex)/sizeof(cplx);
    for (const gemm_panel_t& pn: p->panels) {
        const index_t slot_block = MIN( nkc, Ysz/(nF*pn.ncol) );
        const index_t ntiles = ((pn.nrow+TILE-1)/TILE)*((pn.ncol+TILE-1)/TILE);
        for (index_t s0=0; s0<nkc; s0+=slot_block) {
            const index_t nslot = MIN( slot_block, nkc-s0 );
            const dim3 blocks( (unsigned)(nslot*pn.ncol), 1, 1 ), tiles( (unsigned)(nslot*ntiles), 1, 1 );
            for (int a=0; a<2; ++a) {
                // pp: G* G + G G*, ph: G G + G* G*, i.e., symmetric in X and Y
                const cplx *X = G[a], *Y = G[l->pp ? 1-a : a];
                gemm_fill_Y<cplx><<<blocks, threads, 0, stream>>>( Ybuf, Y, p->cols+pn.col, (int)pn.ncol,
                        (int)s0, (int)nb2, mesh );
                timer->lap( T_FILL_Y );
                gemm_small<acc_t><<<tiles, warp, 0, stream>>>( g->Cbuf + s0*pn.nrow*pn.ncol,
                        X + (s0*nb2 + pn.row)*nF, Ybuf, (int)pn.nrow, (int)pn.ncol, (int)nF,
                        nb2*nF, pn.ncol*nF, a > 0 );
                timer->lap( T_GEMM );
            }
        }
        for (index_t t=pn.task_beg; t<pn.task_end; ) {
            const index_t n = MIN( g->nfft-nbuf, pn.task_end-t );
            const dim3 blocks( (unsigned)n, 1, 1 );
            gemm_gather_C<<<blocks, threads, 0, stream>>>( g->fft + nbuf*nkc, g->Cbuf, p->gather+t, mesh );
            timer->lap( T_FFT );
            nbuf += n, t += n;
            if (nbuf == g->nfft) flush();
        }
    }
    flush();
}

void tu_loop_gemm_gpu( cuda_prop_descr_t* cp, bool pp, complex128_t* const L,
        const complex128_t* const GF, const complex128_t* const GFconj, const index_t n_orb,
        const index_t n_orbff, const index_t n_spin, const index_t nktot, const index_t my_nk,
        const index_t* nkref, const index_t* const c2c_map, const index_t* nkref_coarse,
        const index_t* const mi_to_ofrom, const index_t* const mi_to_oto,
        const index_t* const mi_to_R, const index_t* const umi_l, const index_t* const umi_r,
        const index_t n_unique_pairs, cbytes_t* L_touched_map ) {
    cuda_setup();
    memset( (void*)L, 0, POW4(n_spin)*POW2(n_orbff)*my_nk*sizeof(complex128_t) );
    if (!cp->gemm_state) cp->gemm_state = new tu_loop_gemm_gpu_t;
    const tu_gpu_info_t ii = tu_gpu_info();

    gemm_loop_t l;
    l.pp = pp;
    for (int i=0; i<3; ++i) l.mesh.nk[i] = nkref_coarse[i], l.mesh.nkf[i] = nkref[i]/nkref_coarse[i];
    l.mesh.sigma = pp ? 1 : -1;
    l.nkc = l.mesh.nk[0]*l.mesh.nk[1]*l.mesh.nk[2];
    l.nF = l.mesh.nkf[0]*l.mesh.nkf[1]*l.mesh.nkf[2];
    l.nb2 = POW2(n_orb*n_spin);
    l.nktot = nktot, l.my_nk = my_nk;
    l.GF[0] = GF, l.GF[1] = GFconj;
    l.c2c_map = c2c_map;
    l.L = L;

    #pragma omp parallel for num_threads(ii.tu_num_of_devices)
    for (int dev=0; dev<ii.tu_num_of_devices; ++dev) {
        const index_t ntasks = cp->_tasks_prop[dev], off = cp->_off_prop[dev];
        if (ntasks < 1) continue;
        CUDA_CHECK( cudaSetDevice( dev ) );
        cudaStream_t stream = ii.tu_gpu_stream[dev];
        gemm_timer_t timer( stream );

        gemm_dev_t* g = cp->gemm_state->dev + dev;
        if (g->valid && g->my_nk != my_nk) gemm_dev_clear( g );
        if (!g->valid) gemm_dev_init( g, cp, ntasks, my_nk, stream );
        gemm_plan_t* p = g->plan + (pp ? 1 : 0);
        if (!p->valid || p->off != off || p->ntasks != ntasks) {
            std::vector<gemm_task_t> tasks = gemm_decode_tasks( pp, off, ntasks, n_orb, n_orbff, n_spin,
                    mi_to_ofrom, mi_to_oto, mi_to_R, umi_l, umi_r, n_unique_pairs );
            gemm_plan_init( g, p, tasks, off, l.nkc, l.nF, dev, pp );
        }
        timer.lap( T_PLAN );

        const gemm_precision_t prec = gemm_choose_precision( dev );
        switch (prec) {
            case GEMM_FP48: gemm_loop_device<acc_fp48>( &l, cp, g, dev, stream, &timer ); break;
            case GEMM_FP32: gemm_loop_device<acc_fp32>( &l, cp, g, dev, stream, &timer ); break;
            default: gemm_loop_device<acc_fp64>( &l, cp, g, dev, stream, &timer ); break;
        }

        if (L_touched_map) {
            for (index_t i=0; i<ntasks; ++i)
            for (index_t k=0; k<my_nk; ++k) {
                #pragma omp atomic
                BITARY_SET( L_touched_map, p->loop_idx[i]*my_nk + k );
            }
        }
        timer.lap( T_OUTPUT );
        timer.print( dev, pp, prec );
    }
    CUDA_CHECK( cudaSetDevice( 0 ) );
}
