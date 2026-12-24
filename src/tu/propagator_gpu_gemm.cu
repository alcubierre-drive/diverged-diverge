/* Copyright (C) 2026 Jonas B. Profe, Lennart Klebl; GPLv3+ (LICENSE.md) */

// GPU version of tu_fft_algorithm_gemm (see propagator_cpu_gemm.c) for the
// reduced TU loop. For every task (c1,c2,D) we need (s = +1/-1 for pp/ph)
//      L(r) = sum_{R: R mod nk = r} [ X1_c1(sR+D) Y1_c2(R) + X2_c1(sR+D) Y2_c2(R) ],
// followed by an FFT of the coarse r. Substituting x = sR + D =: r' + nk·F' gives
//      C_r'[c1,c2] = sum_F' X_c1(r' + nk·F') Y_c2( s(r' + nk·F' - D) ),
// where r = s(r'-D) mod nk. X is thus used *in place* by a ZGEMM that is
// (strided) batched over the 'slots' r', only the few columns Y_c2 must be
// shifted/reflected into a buffer, once per D. Without the substitution, the slot
// is r itself, Y is used in place and X_c1(sR+D) goes to the buffer. For each D, we
// buffer whatever has fewer components. This matters for multiple devices/ranks,
// because their tasks are distributed along c1. The Green's functions are kept as
// [r][c][F] on the device.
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

// single (batched) GEMM: contiguous rows c1 and a contiguous subset of the columns
// in the buffer
typedef struct { index_t c1, nrow, col, ncol, coff; } gemm_item_t;

// everything that shares D and the buffered components
typedef struct {
    int e[3]; // shift of the buffered components
    index_t col_off, ncol;
    index_t item_beg, item_end;
    index_t task_beg, task_end;
} gemm_panel_t;

struct gemm_plan_t {
    bool valid = false;
    index_t off = -1, ntasks = -1;
    std::vector<gemm_panel_t> panels;
    std::vector<gemm_item_t> items;
    std::vector<index_t> loop_idx; // of the tasks in panel order
    int* cols = NULL; // device: components in the buffer
    gemm_gather_t* gather = NULL; // device: (ntasks,)
};

struct gemm_dev_t {
    bool valid = false;
    index_t my_nk = -1;
    index_t budget = 0; // for Ybuf and Cbuf, in elements
    index_t nfft = 0;
    index_t Ysz = 0, Csz = 0;
    cuDoubleComplex *Ybuf = NULL, *Cbuf = NULL, *fft = NULL, *res = NULL;
    cuDoubleComplex *res_host = NULL;
    cufftHandle fft_plan;
    gemm_plan_t plan[2]; // [pp]
};

struct tu_loop_gemm_gpu_t { gemm_dev_t dev[32]; };

/* ======= *
 * kernels *
 * ======= */

static inline __device__ int posmod_dev( int a, int b ) {
    int m = a % b;
    return m < 0 ? m + b : m;
}

// [k] -> [r][c][F] for a single component c
__global__ void gemm_gf_layout( cuDoubleComplex* __restrict__ const G,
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
    G[((index_t)r*nb2 + c)*nF + F] = in[k];
}

// Y[slot][col][F'] = G_cols[col]( s(slot + nk·F') + e ), one block per (slot,col)
__global__ void gemm_fill_Y( cuDoubleComplex* __restrict__ const Y,
        const cuDoubleComplex* __restrict__ const G, const int* __restrict__ const cols,
        const int ncol, const int slot0, const int nb2, const int e0, const int e1,
        const int e2, const gemm_mesh_t m ) {
    const int slot = slot0 + blockIdx.x/ncol, col = blockIdx.x%ncol;
    const int rp[3] = { slot/(m.nk[1]*m.nk[2]), (slot/m.nk[2])%m.nk[1], slot%m.nk[2] };
    const int e[3] = { e0, e1, e2 };
    int r[3], c[3];
    for (int i=0; i<3; ++i) {
        const int u = m.sigma*rp[i] + e[i];
        r[i] = posmod_dev( u, m.nk[i] );
        c[i] = (u - r[i])/m.nk[i];
    }
    const index_t nF = m.nkf[0]*m.nkf[1]*m.nkf[2];
    const index_t rr = r[2] + m.nk[2]*(r[1] + m.nk[1]*r[0]);
    const cuDoubleComplex* __restrict__ const src = G + (rr*nb2 + cols[col])*nF;
    cuDoubleComplex* __restrict__ const dst = Y + (index_t)blockIdx.x*nF;
    for (int F=threadIdx.x; F<nF; F+=blockDim.x) {
        const int Fz = posmod_dev( c[2] + m.sigma*(F%m.nkf[2]), m.nkf[2] ),
                  Fy = posmod_dev( c[1] + m.sigma*((F/m.nkf[2])%m.nkf[1]), m.nkf[1] ),
                  Fx = posmod_dev( c[0] + m.sigma*(F/(m.nkf[2]*m.nkf[1])), m.nkf[0] );
        dst[F] = src[Fz + m.nkf[2]*(Fy + m.nkf[1]*Fx)];
    }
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

// rows [c1,c1+nrow) times columns [col,col+ncol) (indexing the columns that exist
// for this D), used by the (sorted) tasks [beg,end)
typedef struct { index_t c1, nrow, col, ncol, beg, end; } gemm_run_t;
typedef struct { index_t beg, end; bool swap; std::vector<int> cols; std::vector<gemm_run_t> runs; } gemm_group_t;

static std::vector<int> gemm_sorted_unique( std::vector<int> v ) {
    std::sort( v.begin(), v.end() );
    v.erase( std::unique( v.begin(), v.end() ), v.end() );
    return v;
}

static void gemm_group_make_runs( gemm_group_t* gr, std::vector<gemm_task_t>& tasks ) {
    std::vector<int> rows;
    for (index_t i=gr->beg; i<gr->end; ++i) {
        rows.push_back( tasks[i].c1 );
        gr->cols.push_back( tasks[i].c2 );
    }
    rows = gemm_sorted_unique( rows );
    gr->cols = gemm_sorted_unique( gr->cols );
    gr->swap = rows.size() < gr->cols.size();
    if (gr->swap) {
        std::swap( rows, gr->cols );
        for (index_t i=gr->beg; i<gr->end; ++i) std::swap( tasks[i].c1, tasks[i].c2 );
        std::sort( tasks.begin()+gr->beg, tasks.begin()+gr->end, gemm_task_less );
    }
    for (index_t i=gr->beg, j; i<gr->end; i=j) {
        for (j=i; j<gr->end && tasks[j].c1 == tasks[i].c1; ++j) {}
        #define COLPOS( x ) (std::lower_bound( gr->cols.begin(), gr->cols.end(), tasks[x].c2 ) \
                - gr->cols.begin())
        const index_t lo = COLPOS( i ), hi = COLPOS( j-1 ) + 1;
        #undef COLPOS
        const gemm_run_t n = { tasks[i].c1, 1, lo, hi-lo, i, j };
        if (!gr->runs.empty()) {
            // extend the previous GEMM as long as that adds little unused work
            gemm_run_t* p = &gr->runs.back();
            const index_t mlo = MIN( p->col, n.col ),
                          mhi = MAX( p->col+p->ncol, n.col+n.ncol ),
                          mrow = n.c1+1 - p->c1;
            const index_t area = p->nrow*p->ncol + n.ncol;
            if (mrow*(mhi-mlo) <= area + area/4 + 4) {
                *p = (gemm_run_t){ p->c1, mrow, mlo, mhi-mlo, p->beg, j };
                continue;
            }
        }
        gr->runs.push_back( n );
    }
}

static void gemm_plan_init( gemm_dev_t* g, gemm_plan_t* p, std::vector<gemm_task_t>& tasks,
        index_t off, index_t nkc, index_t nF, int dev, bool pp ) {
    gemm_plan_clear( p );
    p->off = off, p->ntasks = tasks.size();
    std::sort( tasks.begin(), tasks.end(), gemm_task_less );

    // group by D, find GEMMs
    std::vector<gemm_group_t> groups;
    index_t max_col = 0, max_area = 0;
    for (index_t i=0, j; i<p->ntasks; i=j) {
        for (j=i; j<p->ntasks && !memcmp( tasks[i].d, tasks[j].d, sizeof(tasks[i].d) ); ++j) {}
        groups.push_back( gemm_group_t() );
        gemm_group_t* gr = &groups.back();
        gr->beg = i, gr->end = j;
        gemm_group_make_runs( gr, tasks );
        index_t area = 0;
        for (const gemm_run_t& r: gr->runs) area += r.nrow*r.ncol;
        max_col = MAX( max_col, (index_t)gr->cols.size() );
        max_area = MAX( max_area, area );
    }
    gemm_buffer_reserve( &g->Ybuf, &g->Ysz, MAX( nF,  MIN( max_col*nF*nkc, g->budget/2 ) ) );
    gemm_buffer_reserve( &g->Cbuf, &g->Csz, MAX( nkc, MIN( max_area*nkc,   g->budget/2 ) ) );

    // split s.t. everything fits into the buffers
    const index_t max_elem = g->Csz/nkc;
    const index_t col_block = MIN( g->Ysz/nF, max_elem );
    std::vector<int> cols;
    std::vector<gemm_gather_t> gather;
    index_t work = 0;
    for (const gemm_group_t& gr: groups) {
        const index_t ncols = gr.cols.size();
        const index_t col_off = cols.size();
        const int sigma = pp ? 1 : -1;
        const int* const d = tasks[gr.beg].d;
        cols.insert( cols.end(), gr.cols.begin(), gr.cols.end() );
        for (index_t cb=0; cb<ncols; cb+=col_block) {
            const index_t ce = MIN( cb+col_block, ncols );
            index_t used = max_elem; // force a new panel
            for (const gemm_run_t& r: gr.runs) {
                const index_t lo = MAX( cb, r.col ), hi = MIN( ce, r.col+r.ncol );
                if (lo >= hi) continue;
                const index_t row_block = max_elem/(hi-lo);
                index_t t = r.beg;
                for (index_t row=r.c1; row<r.c1+r.nrow; row+=row_block) {
                    const index_t nrow = MIN( row_block, r.c1+r.nrow-row );
                    const index_t area = nrow*(hi-lo);
                    if (used + area > max_elem) {
                        const int es = gr.swap ? 1 : -sigma;
                        gemm_panel_t pn = { { es*d[0], es*d[1], es*d[2] },
                            col_off+cb, ce-cb, (index_t)p->items.size(), (index_t)p->items.size(),
                            (index_t)gather.size(), (index_t)gather.size() };
                        p->panels.push_back( pn );
                        used = 0;
                    }
                    const index_t coff = used*nkc;
                    index_t ntask = 0;
                    for (; t<r.end && tasks[t].c1 < row+nrow; ++t) {
                        const index_t col = std::lower_bound( gr.cols.begin(), gr.cols.end(),
                                tasks[t].c2 ) - gr.cols.begin();
                        if (col < lo || col >= hi) continue;
                        gemm_gather_t ga = { coff + (tasks[t].c1-row) + nrow*(col-lo), area,
                            { gr.swap ? 0 : d[0], gr.swap ? 0 : d[1], gr.swap ? 0 : d[2] },
                            gr.swap ? 1 : sigma };
                        gather.push_back( ga );
                        p->loop_idx.push_back( tasks[t].loop_idx );
                        ntask++;
                    }
                    if (!ntask) continue;
                    gemm_item_t it = { row, nrow, lo-cb, hi-lo, coff };
                    p->items.push_back( it );
                    p->panels.back().item_end = p->items.size();
                    p->panels.back().task_end = gather.size();
                    used += area;
                    work += area;
                }
            }
        }
    }
    CUDA_CHECK( cudaMalloc( (void**)&p->cols, cols.size()*sizeof(int) ) );
    CUDA_CHECK( cudaMemcpy( p->cols, cols.data(), cols.size()*sizeof(int), cudaMemcpyHostToDevice ) );
    CUDA_CHECK( cudaMalloc( (void**)&p->gather, gather.size()*sizeof(gemm_gather_t) ) );
    CUDA_CHECK( cudaMemcpy( p->gather, gather.data(), gather.size()*sizeof(gemm_gather_t),
                cudaMemcpyHostToDevice ) );
    p->valid = true;
    mpi_vrb_printf( "TU:prop GPU %d: %s gemm loop, %li tasks, %li D, %li panels, %li GEMMs, "
            "fill %.2f, buffers %.2fGiB\n", dev, pp ? "pp" : "ph", (long)p->ntasks,
            (long)groups.size(), (long)p->panels.size(), (long)p->items.size(),
            (double)p->ntasks/(double)MAX( work, 1 ),
            (double)((g->Ysz+g->Csz)*sizeof(cuDoubleComplex))/(double)(1l<<30) );
}

/* ==== *
 * loop *
 * ==== */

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

    gemm_mesh_t mesh;
    for (int i=0; i<3; ++i) mesh.nk[i] = nkref_coarse[i], mesh.nkf[i] = nkref[i]/nkref_coarse[i];
    mesh.sigma = pp ? 1 : -1;
    const index_t nkc = mesh.nk[0]*mesh.nk[1]*mesh.nk[2];
    const index_t nF = mesh.nkf[0]*mesh.nkf[1]*mesh.nkf[2];
    const index_t nb2 = POW2(n_orb*n_spin);

    #pragma omp parallel for num_threads(ii.tu_num_of_devices)
    for (int dev=0; dev<ii.tu_num_of_devices; ++dev) {
        const index_t ntasks = cp->_tasks_prop[dev], off = cp->_off_prop[dev];
        if (ntasks < 1) continue;
        CUDA_CHECK( cudaSetDevice( dev ) );
        cudaStream_t stream = ii.tu_gpu_stream[dev];
        cublasHandle_t handle = cp->cublas_handle[dev];
        CUBLAS_CHECK( cublasSetStream( handle, stream ) );

        gemm_dev_t* g = cp->gemm_state->dev + dev;
        if (g->valid && g->my_nk != my_nk) gemm_dev_clear( g );
        if (!g->valid) gemm_dev_init( g, cp, ntasks, my_nk, stream );
        gemm_plan_t* p = g->plan + (pp ? 1 : 0);
        if (!p->valid || p->off != off || p->ntasks != ntasks) {
            // flat index -> task as in {pp,ph}_bubble_momenta_handler_fft_red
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
            gemm_plan_init( g, p, tasks, off, nkc, nF, dev, pp );
        }

        // upload & change layout component by component, buf_GG is the scratch space
        CUDA_CHECK( cudaMemcpyAsync( cp->c_to_c_q[dev], c2c_map, sizeof(index_t)*my_nk,
                    cudaMemcpyHostToDevice, stream ) );
        const complex128_t* const Ghost[2] = { GF, GFconj };
        cuDoubleComplex* const G[2] = { cp->GF_fft[dev], cp->GF_fft_conj[dev] };
        const dim3 threads( 256, 1, 1 );
        const dim3 gf_blocks( (unsigned)((nktot+255)/256), 1, 1 );
        for (int a=0; a<2; ++a)
        for (index_t c=0; c<nb2; ++c) {
            CUDA_CHECK( cudaMemcpyAsync( cp->buf_GG[dev], Ghost[a]+c*nktot,
                        nktot*sizeof(cuDoubleComplex), cudaMemcpyHostToDevice, stream ) );
            gemm_gf_layout<<<gf_blocks, threads, 0, stream>>>( G[a], cp->buf_GG[dev], (int)c,
                    (int)nb2, nktot, mesh );
        }

        index_t nbuf = 0, done = 0; // tasks waiting in g->fft, tasks written to L
        auto flush = [&]() {
            if (!nbuf) return;
            CUFFT_CHECK( cufftExecZ2Z( g->fft_plan, g->fft, g->fft, pp ? CUFFT_FORWARD : CUFFT_INVERSE ) );
            const dim3 blocks( (unsigned)nbuf, 1, 1 );
            gemm_pick_q<<<blocks, threads, 0, stream>>>( g->res, g->fft, cp->c_to_c_q[dev], my_nk, nkc );
            CUDA_CHECK( cudaMemcpyAsync( g->res_host, g->res, nbuf*my_nk*sizeof(cuDoubleComplex),
                        cudaMemcpyDeviceToHost, stream ) );
            CUDA_CHECK( cudaStreamSynchronize( stream ) );
            for (index_t i=0; i<nbuf; ++i)
                memcpy( (void*)(L + p->loop_idx[done+i]*my_nk), g->res_host + i*my_nk,
                        my_nk*sizeof(complex128_t) );
            done += nbuf;
            nbuf = 0;
        };

        const cuDoubleComplex one = make_cuDoubleComplex( 1.0, 0.0 ),
                              zero = make_cuDoubleComplex( 0.0, 0.0 );
        for (const gemm_panel_t& pn: p->panels) {
            const index_t slot_block = MIN( nkc, g->Ysz/(nF*pn.ncol) );
            for (index_t s0=0; s0<nkc; s0+=slot_block) {
                const index_t nslot = MIN( slot_block, nkc-s0 );
                const dim3 blocks( (unsigned)(nslot*pn.ncol), 1, 1 );
                for (int a=0; a<2; ++a) {
                    // pp: G* G + G G*, ph: G G + G* G*, i.e., symmetric in X and Y
                    const cuDoubleComplex *X = G[a], *Y = G[pp ? 1-a : a];
                    gemm_fill_Y<<<blocks, threads, 0, stream>>>( g->Ybuf, Y, p->cols+pn.col_off,
                            (int)pn.ncol, (int)s0, (int)nb2, pn.e[0], pn.e[1], pn.e[2], mesh );
                    for (index_t i=pn.item_beg; i<pn.item_end; ++i) {
                        const gemm_item_t it = p->items[i];
                        const index_t area = it.nrow*it.ncol;
                        CUBLAS_CHECK( cublasZgemmStridedBatched( handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                    (int)it.nrow, (int)it.ncol, (int)nF, &one,
                                    X + (s0*nb2 + it.c1)*nF, (int)nF, (long long)(nb2*nF),
                                    g->Ybuf + it.col*nF, (int)nF, (long long)(pn.ncol*nF),
                                    a ? &one : &zero, g->Cbuf + it.coff + s0*area, (int)it.nrow,
                                    (long long)area, (int)nslot ) );
                    }
                }
            }
            for (index_t t=pn.task_beg; t<pn.task_end; ) {
                const index_t n = MIN( g->nfft-nbuf, pn.task_end-t );
                const dim3 blocks( (unsigned)n, 1, 1 );
                gemm_gather_C<<<blocks, threads, 0, stream>>>( g->fft + nbuf*nkc, g->Cbuf,
                        p->gather+t, mesh );
                nbuf += n, t += n;
                if (nbuf == g->nfft) flush();
            }
        }
        flush();

        if (L_touched_map) {
            for (index_t i=0; i<ntasks; ++i)
            for (index_t k=0; k<my_nk; ++k) {
                #pragma omp atomic
                BITARY_SET( L_touched_map, p->loop_idx[i]*my_nk + k );
            }
        }
    }
    CUDA_CHECK( cudaSetDevice( 0 ) );
}
