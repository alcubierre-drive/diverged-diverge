from diverge.helpers import *
from diverge.helpers import String, ReturnString, _libs
from ctypes import *
import os

def info():
    r"""
    print information on the shared library
    """
    try:
        info_str = str(_libs["divERGe"].access['cdecl'])
    except:
        info_str = "libdivERGe.so not found, or unable to use it."
    try:
        mpi_py_eprint( info_str )
    except:
        pass
    return info_str

if not _libs["divERGe"] is None:

    class struct_str1024_t(Structure):
        pass
    struct_str1024_t.__slots__ = [ 'str', ]
    struct_str1024_t._fields_ = [ ('str', c_char * 128), ]
    str1024_t = struct_str1024_t

    class struct_constants_t(Structure):
        pass
    struct_constants_t.__slots__ = [
        # ABI relevant
        '_MAX_N_ORBS',
        '_MAX_NAME_LENGTH',
        '_MAX_N_SYM',
        '_MAX_ORBS_PER_SITE',
        '_DIVERGE_EPS_MESH',
        '_USE_GF_FLOATS',
        '_BATCHED_EIGEN_NCHUNKS_AUTONUM',
        '_BATCHED_EIGEN_NCHUNKS_AUTOSIZE_GB',
        '_DIVERGE_FLOW_STEP_EIGCHAN_PITER_ARPACK',
        '_DIVERGE_FLOW_STEP_EIGCHAN_PITER_FROM_STEP',
        '_DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_SVD',
        '_DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_PITER',
        '_DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_ARPACK',
        '_DIVERGE_MODEL_MAGIC_NUMBER',
        '_DIVERGE_MODEL_NBANDSTRUCTURE',
        '_DIVERGE_QNAN_DISABLE_CLANG_OPTS',
        '_GRID_FF_SHELL_DISTANCE',
        '_USE_MKL',
        '_USE_MPI',
        '_USE_NO_LAPACKE',
        '_SHARED_MEM_MPI_IMPL',
        '_SHARED_MEM_POSIX_IMPL',
        # internal to the library, not ABI relevant, informational only
        '_USE_CUDA',
        '_BATCHED_GEMM_N_LL_NUM_EXHAUSTIVE_VARIANTS',
        '_CUDA_CIRCUMVENT_CONSTEXPR',
        '_CUDA_DEFINE_ATOMIC_ADD',
        '_DIVERGE_GRID_PARALLEL_BATCHED_GEMM',
        '_DIVERGE_FLOW_STEP_EIGCHAN_PITER_MAXITER',
        '_DIVERGE_FLOW_STEP_EIGCHAN_PITER_TOL',
        '_DIVERGE_LOG_COLORLESS',
        '_DIVERGE_LOG_GRAYSCALE',
        '_DIVERGE_LOG_NAMELESS',
        '_DIVERGE_NO_ABORT_ON_GPU_ERROR',
        '_DIVERGE_NO_REMOVE_COLORS_FILE_OUTPUT',
        '_DIVERGE_OPENBLAS_LIMIT_THREADS',
        '_USE_OPENBLAS_SINGLE_THREAD_GEMM',
        '_DIVERGE_USE_ZHEEVD',
        '_BATCHED_SVD_THREAD_CNT_MAX',
        '_DIVERGE_GETLINE_MAX',
        '_DIVERGE_SKIP_TESTS',
        '_DIVERGE_SKIP_TESTS_LINALG',
        '_CT_NO_FORK',
        '_DIVERGE_TU_INPLACE_PERMUTE',
        '_DIVERGE_TU_GF_COARSIFY_FFT',
        '_DIVERGE_UNIQUE_ORBFF_FIND_HASHTABLE',
        '_TU_POST_USE_BATCHED_SVD_U',
        '_TU_PROJ_TIMING',
        '_TU_LOOP_GPU_TIMING',
        '_TU_PROJ_BLOCK_BYTES',
        '_TU_VERTEX_RECO_GPU_ZGEMM',
        '_LDOS_KERNEL_GPU_DEV_MAXNOS',
        '_LDOS_KERNEL_GPU_DEV_NTHREADS',
        '_CLOG_MISSING',
        '_LEAVE_EIGEN_BROKEN',
        '_DIVERGE_POST_MAGIC_NUMBER_GRID',
        '_DIVERGE_POST_MAGIC_NUMBER_NPATCH',
        '_MAX_THREADS_PER_BLOCK',
        '_MKL_FORCE_AVX_KERNEL_ON_EPYC',
        '_NDEBUG',
        '_NDEBUG_SKIP_ERROR_LINES',
        '_NPATCH_ALMOST_ZERO',
        '_NPATCH_PERIODIC_NORM_NG',
        '_SKIP_EIGEN3_INCLUDE_PREFIX',
        '_SKIP_FLOW_TIMING',
        '_DIVERGE_POST_MAGIC_NUMBER_TU',
        '_USE_ARPACK_EIGENSOLVER',
        '_USE_COMPRESSED_OUTPUT',
        '_USE_DYNAMIC_RECONSTRUCT_SCHEDULE',
        '_MERGESORT_DEFAULT_TASK_SIZE',
        '_USE_ALTERNATIVE_TIME',
        '_USE_EIGEN_BATCHED_GEMM',
        '_USE_EIGEN3_CPU_EIGENSOLVER',
        '_USE_EIGEN3_CPU_EIGENSOLVER_EXTENSIVE',
        '_BATCHED_EIGEN_FORCE_CPU',
        '_USE_NO_BLAS_VERTEX_LOOP',
        '_USE_SERIAL_FFTW',
        '_USE_SHARED_MEM',
        '_MEMFD_NOT_SUPPORTED',
        '_USE_MPI_FFTW',
        '_PACK_MPI_MULTIPLIER',
        '_TU_GPU_MPI_ALLOC_PRINT',
        '_CUDA_MEM_ALIGN',
        '_MPI_VERBOSE_ALLOCATION_PRINT',
        '_TRANSPOSE_MPI_FFT_BUFFERS',
        '_DIVERGE_OLD_W90_READER',
        '_DIVERGE_TU_PROJ_TO_R_VTREE',
        '_XVTREE_ALIGNMENT_PRINT',
        '_PADDING',
        # char arrays last, so that everything before them stays aligned
        '_CUBLAS_BATCHED_GEMM_CALL',
        '_CUDA_VERSION_STR',
        '_DIVERGE_LOG_PREFIX',
        # pads the struct up to a multiple of 512 bits

    ]
    struct_constants_t._fields_ = [
        # ABI relevant
        ('_MAX_N_ORBS',                                c_int64),
        ('_MAX_NAME_LENGTH',                           c_int64),
        ('_MAX_N_SYM',                                 c_int64),
        ('_MAX_ORBS_PER_SITE',                         c_int64),
        ('_DIVERGE_EPS_MESH',                          c_double),
        ('_USE_GF_FLOATS',                             c_int64),
        ('_BATCHED_EIGEN_NCHUNKS_AUTONUM',             c_int64),
        ('_BATCHED_EIGEN_NCHUNKS_AUTOSIZE_GB',         c_int64),
        ('_DIVERGE_FLOW_STEP_EIGCHAN_PITER_ARPACK',    c_int64),
        ('_DIVERGE_FLOW_STEP_EIGCHAN_PITER_FROM_STEP', c_int64),
        ('_DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_SVD', c_int64),
        ('_DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_PITER', c_int64),
        ('_DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_ARPACK', c_int64),
        ('_DIVERGE_MODEL_MAGIC_NUMBER',                c_int64),
        ('_DIVERGE_MODEL_NBANDSTRUCTURE',              c_int64),
        ('_DIVERGE_QNAN_DISABLE_CLANG_OPTS',           c_int64),
        ('_GRID_FF_SHELL_DISTANCE',                    c_double),
        ('_USE_MKL',                                   c_int64),
        ('_USE_MPI',                                   c_int64),
        ('_USE_NO_LAPACKE',                            c_int64),
        ('_SHARED_MEM_MPI_IMPL',                       c_int64),
        ('_SHARED_MEM_POSIX_IMPL',                     c_int64),
        # internal to the library, not ABI relevant, informational only
        ('_USE_CUDA',                                  c_int64),
        ('_BATCHED_GEMM_N_LL_NUM_EXHAUSTIVE_VARIANTS', c_int64),
        ('_CUDA_CIRCUMVENT_CONSTEXPR',                 c_int64),
        ('_CUDA_DEFINE_ATOMIC_ADD',                    c_int64),
        ('_DIVERGE_GRID_PARALLEL_BATCHED_GEMM',        c_int64),
        ('_DIVERGE_FLOW_STEP_EIGCHAN_PITER_MAXITER',   c_int64),
        ('_DIVERGE_FLOW_STEP_EIGCHAN_PITER_TOL',       c_double),
        ('_DIVERGE_LOG_COLORLESS',                     c_int64),
        ('_DIVERGE_LOG_GRAYSCALE',                     c_int64),
        ('_DIVERGE_LOG_NAMELESS',                      c_int64),
        ('_DIVERGE_NO_ABORT_ON_GPU_ERROR',             c_int64),
        ('_DIVERGE_NO_REMOVE_COLORS_FILE_OUTPUT',      c_int64),
        ('_DIVERGE_OPENBLAS_LIMIT_THREADS',            c_int64),
        ('_USE_OPENBLAS_SINGLE_THREAD_GEMM',           c_int64),
        ('_DIVERGE_USE_ZHEEVD',                        c_int64),
        ('_BATCHED_SVD_THREAD_CNT_MAX',                c_int64),
        ('_DIVERGE_GETLINE_MAX',                       c_int64),
        ('_DIVERGE_SKIP_TESTS',                        c_int64),
        ('_DIVERGE_SKIP_TESTS_LINALG',                 c_int64),
        ('_CT_NO_FORK',                                c_int64),
        ('_DIVERGE_TU_INPLACE_PERMUTE',                c_int64),
        ('_DIVERGE_TU_GF_COARSIFY_FFT',                c_int64),
        ('_DIVERGE_UNIQUE_ORBFF_FIND_HASHTABLE',       c_int64),
        ('_TU_POST_USE_BATCHED_SVD_U',                 c_int64),
        ('_TU_PROJ_TIMING',                            c_int64),
        ('_TU_LOOP_GPU_TIMING',                        c_int64),
        ('_TU_PROJ_BLOCK_BYTES',                       c_int64),
        ('_TU_VERTEX_RECO_GPU_ZGEMM',                  c_int64),
        ('_LDOS_KERNEL_GPU_DEV_MAXNOS',                c_int64),
        ('_LDOS_KERNEL_GPU_DEV_NTHREADS',              c_int64),
        ('_CLOG_MISSING',                              c_int64),
        ('_LEAVE_EIGEN_BROKEN',                        c_int64),
        ('_DIVERGE_POST_MAGIC_NUMBER_GRID',            c_int64),
        ('_DIVERGE_POST_MAGIC_NUMBER_NPATCH',          c_int64),
        ('_MAX_THREADS_PER_BLOCK',                     c_int64),
        ('_MKL_FORCE_AVX_KERNEL_ON_EPYC',              c_int64),
        ('_NDEBUG',                                    c_int64),
        ('_NDEBUG_SKIP_ERROR_LINES',                   c_int64),
        ('_NPATCH_ALMOST_ZERO',                        c_double),
        ('_NPATCH_PERIODIC_NORM_NG',                   c_int64),
        ('_SKIP_EIGEN3_INCLUDE_PREFIX',                c_int64),
        ('_SKIP_FLOW_TIMING',                          c_int64),
        ('_DIVERGE_POST_MAGIC_NUMBER_TU',              c_int64),
        ('_USE_ARPACK_EIGENSOLVER',                    c_int64),
        ('_USE_COMPRESSED_OUTPUT',                     c_int64),
        ('_USE_DYNAMIC_RECONSTRUCT_SCHEDULE',          c_int64),
        ('_MERGESORT_DEFAULT_TASK_SIZE',               c_int64),
        ('_USE_ALTERNATIVE_TIME',                      c_int64),
        ('_USE_EIGEN_BATCHED_GEMM',                    c_int64),
        ('_USE_EIGEN3_CPU_EIGENSOLVER',                c_int64),
        ('_USE_EIGEN3_CPU_EIGENSOLVER_EXTENSIVE',      c_int64),
        ('_BATCHED_EIGEN_FORCE_CPU',                   c_int64),
        ('_USE_NO_BLAS_VERTEX_LOOP',                   c_int64),
        ('_USE_SERIAL_FFTW',                           c_int64),
        ('_USE_SHARED_MEM',                            c_int64),
        ('_MEMFD_NOT_SUPPORTED',                       c_int64),
        ('_USE_MPI_FFTW',                              c_int64),
        ('_PACK_MPI_MULTIPLIER',                       c_int64),
        ('_TU_GPU_MPI_ALLOC_PRINT',                    c_int64),
        ('_CUDA_MEM_ALIGN',                            c_int64),
        ('_MPI_VERBOSE_ALLOCATION_PRINT',              c_int64),
        ('_TRANSPOSE_MPI_FFT_BUFFERS',                 c_int64),
        ('_DIVERGE_OLD_W90_READER',                    c_int64),
        ('_DIVERGE_TU_PROJ_TO_R_VTREE',                c_int64),
        ('_XVTREE_ALIGNMENT_PRINT',                    c_int64),
        ('_PADDING',                                   c_char * 8),
        # char arrays last, so that everything before them stays aligned
        ('_CUBLAS_BATCHED_GEMM_CALL',                  struct_str1024_t),
        ('_CUDA_VERSION_STR',                          struct_str1024_t),
        ('_DIVERGE_LOG_PREFIX',                        struct_str1024_t),
        # pads the struct up to a multiple of 512 bits

    ]
    constants_t = struct_constants_t
    constants = _libs["divERGe"].get("diverge_constants", "cdecl")
    constants.argtypes = []
    constants.restype = constants_t
    _CONSTANTS_ = constants()

    # ABI relevant: a consumer of the library must agree with these
    MAX_N_ORBS                                = _CONSTANTS_._MAX_N_ORBS
    MAX_NAME_LENGTH                           = _CONSTANTS_._MAX_NAME_LENGTH
    MAX_N_SYM                                 = _CONSTANTS_._MAX_N_SYM
    MAX_ORBS_PER_SITE                         = _CONSTANTS_._MAX_ORBS_PER_SITE
    DIVERGE_EPS_MESH                          = _CONSTANTS_._DIVERGE_EPS_MESH
    USE_GF_FLOATS                             = _CONSTANTS_._USE_GF_FLOATS
    BATCHED_EIGEN_NCHUNKS_AUTONUM             = _CONSTANTS_._BATCHED_EIGEN_NCHUNKS_AUTONUM
    BATCHED_EIGEN_NCHUNKS_AUTOSIZE_GB         = _CONSTANTS_._BATCHED_EIGEN_NCHUNKS_AUTOSIZE_GB
    DIVERGE_FLOW_STEP_EIGCHAN_PITER_ARPACK    = _CONSTANTS_._DIVERGE_FLOW_STEP_EIGCHAN_PITER_ARPACK
    DIVERGE_FLOW_STEP_EIGCHAN_PITER_FROM_STEP = _CONSTANTS_._DIVERGE_FLOW_STEP_EIGCHAN_PITER_FROM_STEP
    DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_SVD = _CONSTANTS_._DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_SVD
    DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_PITER = _CONSTANTS_._DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_PITER
    DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_ARPACK = _CONSTANTS_._DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_ARPACK
    DIVERGE_MODEL_MAGIC_NUMBER                = _CONSTANTS_._DIVERGE_MODEL_MAGIC_NUMBER
    DIVERGE_MODEL_NBANDSTRUCTURE              = _CONSTANTS_._DIVERGE_MODEL_NBANDSTRUCTURE
    DIVERGE_QNAN_DISABLE_CLANG_OPTS           = _CONSTANTS_._DIVERGE_QNAN_DISABLE_CLANG_OPTS
    GRID_FF_SHELL_DISTANCE                    = _CONSTANTS_._GRID_FF_SHELL_DISTANCE
    USE_MKL                                   = _CONSTANTS_._USE_MKL
    USE_MPI                                   = _CONSTANTS_._USE_MPI
    USE_NO_LAPACKE                            = _CONSTANTS_._USE_NO_LAPACKE
    SHARED_MEM_MPI_IMPL                       = _CONSTANTS_._SHARED_MEM_MPI_IMPL
    SHARED_MEM_POSIX_IMPL                     = _CONSTANTS_._SHARED_MEM_POSIX_IMPL

    # internal to the library, not ABI relevant, informational only
    USE_CUDA                                  = _CONSTANTS_._USE_CUDA
    BATCHED_GEMM_N_LL_NUM_EXHAUSTIVE_VARIANTS = _CONSTANTS_._BATCHED_GEMM_N_LL_NUM_EXHAUSTIVE_VARIANTS
    CUDA_CIRCUMVENT_CONSTEXPR                 = _CONSTANTS_._CUDA_CIRCUMVENT_CONSTEXPR
    CUDA_DEFINE_ATOMIC_ADD                    = _CONSTANTS_._CUDA_DEFINE_ATOMIC_ADD
    DIVERGE_GRID_PARALLEL_BATCHED_GEMM        = _CONSTANTS_._DIVERGE_GRID_PARALLEL_BATCHED_GEMM
    DIVERGE_FLOW_STEP_EIGCHAN_PITER_MAXITER   = _CONSTANTS_._DIVERGE_FLOW_STEP_EIGCHAN_PITER_MAXITER
    DIVERGE_FLOW_STEP_EIGCHAN_PITER_TOL       = _CONSTANTS_._DIVERGE_FLOW_STEP_EIGCHAN_PITER_TOL
    DIVERGE_LOG_COLORLESS                     = _CONSTANTS_._DIVERGE_LOG_COLORLESS
    DIVERGE_LOG_GRAYSCALE                     = _CONSTANTS_._DIVERGE_LOG_GRAYSCALE
    DIVERGE_LOG_NAMELESS                      = _CONSTANTS_._DIVERGE_LOG_NAMELESS
    DIVERGE_NO_ABORT_ON_GPU_ERROR             = _CONSTANTS_._DIVERGE_NO_ABORT_ON_GPU_ERROR
    DIVERGE_NO_REMOVE_COLORS_FILE_OUTPUT      = _CONSTANTS_._DIVERGE_NO_REMOVE_COLORS_FILE_OUTPUT
    DIVERGE_OPENBLAS_LIMIT_THREADS            = _CONSTANTS_._DIVERGE_OPENBLAS_LIMIT_THREADS
    USE_OPENBLAS_SINGLE_THREAD_GEMM           = _CONSTANTS_._USE_OPENBLAS_SINGLE_THREAD_GEMM
    DIVERGE_USE_ZHEEVD                        = _CONSTANTS_._DIVERGE_USE_ZHEEVD
    BATCHED_SVD_THREAD_CNT_MAX                = _CONSTANTS_._BATCHED_SVD_THREAD_CNT_MAX
    DIVERGE_GETLINE_MAX                       = _CONSTANTS_._DIVERGE_GETLINE_MAX
    DIVERGE_SKIP_TESTS                        = _CONSTANTS_._DIVERGE_SKIP_TESTS
    DIVERGE_SKIP_TESTS_LINALG                 = _CONSTANTS_._DIVERGE_SKIP_TESTS_LINALG
    CT_NO_FORK                                = _CONSTANTS_._CT_NO_FORK
    DIVERGE_TU_INPLACE_PERMUTE                = _CONSTANTS_._DIVERGE_TU_INPLACE_PERMUTE
    DIVERGE_TU_GF_COARSIFY_FFT                = _CONSTANTS_._DIVERGE_TU_GF_COARSIFY_FFT
    DIVERGE_UNIQUE_ORBFF_FIND_HASHTABLE       = _CONSTANTS_._DIVERGE_UNIQUE_ORBFF_FIND_HASHTABLE
    TU_POST_USE_BATCHED_SVD_U                 = _CONSTANTS_._TU_POST_USE_BATCHED_SVD_U
    TU_PROJ_TIMING                            = _CONSTANTS_._TU_PROJ_TIMING
    TU_LOOP_GPU_TIMING                        = _CONSTANTS_._TU_LOOP_GPU_TIMING
    TU_PROJ_BLOCK_BYTES                       = _CONSTANTS_._TU_PROJ_BLOCK_BYTES
    TU_VERTEX_RECO_GPU_ZGEMM                  = _CONSTANTS_._TU_VERTEX_RECO_GPU_ZGEMM
    LDOS_KERNEL_GPU_DEV_MAXNOS                = _CONSTANTS_._LDOS_KERNEL_GPU_DEV_MAXNOS
    LDOS_KERNEL_GPU_DEV_NTHREADS              = _CONSTANTS_._LDOS_KERNEL_GPU_DEV_NTHREADS
    CLOG_MISSING                              = _CONSTANTS_._CLOG_MISSING
    LEAVE_EIGEN_BROKEN                        = _CONSTANTS_._LEAVE_EIGEN_BROKEN
    DIVERGE_POST_MAGIC_NUMBER_GRID            = _CONSTANTS_._DIVERGE_POST_MAGIC_NUMBER_GRID
    DIVERGE_POST_MAGIC_NUMBER_NPATCH          = _CONSTANTS_._DIVERGE_POST_MAGIC_NUMBER_NPATCH
    MAX_THREADS_PER_BLOCK                     = _CONSTANTS_._MAX_THREADS_PER_BLOCK
    MKL_FORCE_AVX_KERNEL_ON_EPYC              = _CONSTANTS_._MKL_FORCE_AVX_KERNEL_ON_EPYC
    NDEBUG                                    = _CONSTANTS_._NDEBUG
    NDEBUG_SKIP_ERROR_LINES                   = _CONSTANTS_._NDEBUG_SKIP_ERROR_LINES
    NPATCH_ALMOST_ZERO                        = _CONSTANTS_._NPATCH_ALMOST_ZERO
    NPATCH_PERIODIC_NORM_NG                   = _CONSTANTS_._NPATCH_PERIODIC_NORM_NG
    SKIP_EIGEN3_INCLUDE_PREFIX                = _CONSTANTS_._SKIP_EIGEN3_INCLUDE_PREFIX
    SKIP_FLOW_TIMING                          = _CONSTANTS_._SKIP_FLOW_TIMING
    DIVERGE_POST_MAGIC_NUMBER_TU              = _CONSTANTS_._DIVERGE_POST_MAGIC_NUMBER_TU
    USE_ARPACK_EIGENSOLVER                    = _CONSTANTS_._USE_ARPACK_EIGENSOLVER
    USE_COMPRESSED_OUTPUT                     = _CONSTANTS_._USE_COMPRESSED_OUTPUT
    USE_DYNAMIC_RECONSTRUCT_SCHEDULE          = _CONSTANTS_._USE_DYNAMIC_RECONSTRUCT_SCHEDULE
    MERGESORT_DEFAULT_TASK_SIZE               = _CONSTANTS_._MERGESORT_DEFAULT_TASK_SIZE
    USE_ALTERNATIVE_TIME                      = _CONSTANTS_._USE_ALTERNATIVE_TIME
    USE_EIGEN_BATCHED_GEMM                    = _CONSTANTS_._USE_EIGEN_BATCHED_GEMM
    USE_EIGEN3_CPU_EIGENSOLVER                = _CONSTANTS_._USE_EIGEN3_CPU_EIGENSOLVER
    USE_EIGEN3_CPU_EIGENSOLVER_EXTENSIVE      = _CONSTANTS_._USE_EIGEN3_CPU_EIGENSOLVER_EXTENSIVE
    BATCHED_EIGEN_FORCE_CPU                   = _CONSTANTS_._BATCHED_EIGEN_FORCE_CPU
    USE_NO_BLAS_VERTEX_LOOP                   = _CONSTANTS_._USE_NO_BLAS_VERTEX_LOOP
    USE_SERIAL_FFTW                           = _CONSTANTS_._USE_SERIAL_FFTW
    USE_SHARED_MEM                            = _CONSTANTS_._USE_SHARED_MEM
    MEMFD_NOT_SUPPORTED                       = _CONSTANTS_._MEMFD_NOT_SUPPORTED
    USE_MPI_FFTW                              = _CONSTANTS_._USE_MPI_FFTW
    PACK_MPI_MULTIPLIER                       = _CONSTANTS_._PACK_MPI_MULTIPLIER
    TU_GPU_MPI_ALLOC_PRINT                    = _CONSTANTS_._TU_GPU_MPI_ALLOC_PRINT
    CUDA_MEM_ALIGN                            = _CONSTANTS_._CUDA_MEM_ALIGN
    MPI_VERBOSE_ALLOCATION_PRINT              = _CONSTANTS_._MPI_VERBOSE_ALLOCATION_PRINT
    TRANSPOSE_MPI_FFT_BUFFERS                 = _CONSTANTS_._TRANSPOSE_MPI_FFT_BUFFERS
    DIVERGE_OLD_W90_READER                    = _CONSTANTS_._DIVERGE_OLD_W90_READER
    DIVERGE_TU_PROJ_TO_R_VTREE                = _CONSTANTS_._DIVERGE_TU_PROJ_TO_R_VTREE
    XVTREE_ALIGNMENT_PRINT                    = _CONSTANTS_._XVTREE_ALIGNMENT_PRINT
    PADDING                                   = _CONSTANTS_._PADDING
    CUBLAS_BATCHED_GEMM_CALL                  = _CONSTANTS_._CUBLAS_BATCHED_GEMM_CALL.str.decode()
    CUDA_VERSION_STR                          = _CONSTANTS_._CUDA_VERSION_STR.str.decode()
    DIVERGE_LOG_PREFIX                        = _CONSTANTS_._DIVERGE_LOG_PREFIX.str.decode()

    class struct_complex128_t(Structure):
        pass
    struct_complex128_t.__slots__ = [ 'x', 'y', ]
    struct_complex128_t._fields_ = [ ('x', c_double), ('y', c_double), ]
    complex128_t = struct_complex128_t

    class struct_complex64_t(Structure):
        pass
    struct_complex64_t.__slots__ = [ 'x', 'y', ]
    struct_complex64_t._fields_ = [ ('x', c_float), ('y', c_float), ]
    complex64_t = struct_complex64_t

    gf_complex_t = complex64_t if USE_GF_FLOATS else complex128_t
    index_t = c_int64

    class struct_lattice_t(Structure):
        pass
    struct_lattice_t.__slots__ = [ 'v', ]
    struct_lattice_t._fields_ = [ ('v', c_double*int(9)), ]
    lattice_t = struct_lattice_t

    # MPI functions
    init_ = _libs["divERGe"].get("diverge_init", "cdecl")
    init_.argtypes = [POINTER(c_int), POINTER(POINTER(POINTER(c_char)))]
    init_.restype = None
    def init( p_argc=None, p_argv=None ):
        init_( p_argc, p_argv )

    finalize = _libs["divERGe"].get("diverge_finalize", "cdecl")
    finalize.argtypes = []
    finalize.restype = None

    embed = _libs["divERGe"].get("diverge_embed", "cdecl")
    embed.argtypes = [c_voidp]
    embed.restype = None

    reset = _libs["divERGe"].get("diverge_reset", "cdecl")
    reset.argtypes = []
    reset.restype = None

    mpi_exit = _libs["divERGe"].get("diverge_mpi_exit", "cdecl")
    mpi_exit.argtypes = [c_int]
    mpi_exit.restype = None

    mpi_wtime = _libs["divERGe"].get("diverge_mpi_wtime", "cdecl")
    mpi_wtime.argtypes = []
    mpi_wtime.restype = c_double

    mpi_get_comm = _libs["divERGe"].get("diverge_mpi_get_comm", "cdecl")
    mpi_get_comm.argtypes = []
    mpi_get_comm.restype = c_voidp

    mpi_distribute = _libs["divERGe"].get("diverge_mpi_distribute", "cdecl")
    mpi_distribute.argtypes = [index_t]
    mpi_distribute.restype = POINTER(index_t)

    distribute = _libs["divERGe"].get("diverge_distribute", "cdecl")
    distribute.argtypes = [index_t, index_t]
    distribute.restype = POINTER(index_t)

    mpi_barrier = _libs["divERGe"].get("diverge_mpi_barrier", "cdecl")
    mpi_barrier.argtypes = []
    mpi_barrier.restype = None

    mpi_comm_size = _libs["divERGe"].get("diverge_mpi_comm_size", "cdecl")
    mpi_comm_size.argtypes = []
    mpi_comm_size.restype = c_int

    mpi_comm_rank = _libs["divERGe"].get("diverge_mpi_comm_rank", "cdecl")
    mpi_comm_rank.argtypes = []
    mpi_comm_rank.restype = c_int

    mpi_allreduce_double_max = _libs["divERGe"].get("diverge_mpi_allreduce_double_max", "cdecl")
    mpi_allreduce_double_max.argtypes = [POINTER(None), POINTER(None), c_int]
    mpi_allreduce_double_max.restype = None

    mpi_allreduce_double_sum = _libs["divERGe"].get("diverge_mpi_allreduce_double_sum", "cdecl")
    mpi_allreduce_double_sum.argtypes = [POINTER(None), POINTER(None), c_int]
    mpi_allreduce_double_sum.restype = None

    mpi_allreduce_complex_sum = _libs["divERGe"].get("diverge_mpi_allreduce_complex_sum", "cdecl")
    mpi_allreduce_complex_sum.argtypes = [POINTER(None), POINTER(None), c_int]
    mpi_allreduce_complex_sum.restype = None

    mpi_allgather_index = _libs["divERGe"].get("diverge_mpi_allgather_index", "cdecl")
    mpi_allgather_index.argtypes = [POINTER(None), POINTER(None), c_int]
    mpi_allgather_index.restype = None

    mpi_allgather_double = _libs["divERGe"].get("diverge_mpi_allgather_double", "cdecl")
    mpi_allgather_double.argtypes = [POINTER(None), POINTER(None), c_int]
    mpi_allgather_double.restype = None

    mpi_send_double = _libs["divERGe"].get("diverge_mpi_send_double", "cdecl")
    mpi_send_double.argtypes = [POINTER(None), c_int, c_int, c_int]
    mpi_send_double.restype = None

    mpi_recv_double = _libs["divERGe"].get("diverge_mpi_recv_double", "cdecl")
    mpi_recv_double.argtypes = [POINTER(None), c_int, c_int, c_int]
    mpi_recv_double.restype = None

    mpi_gatherv_cdoub = _libs["divERGe"].get("diverge_mpi_gatherv_cdoub", "cdecl")
    mpi_gatherv_cdoub.argtypes = [POINTER(None), c_int, POINTER(None), POINTER(c_int), POINTER(c_int), c_int]
    mpi_gatherv_cdoub.restype = None

    mpi_write_cdoub_to_file = _libs["divERGe"].get("diverge_mpi_write_cdoub_to_file", "cdecl")
    mpi_write_cdoub_to_file.argtypes = [String, POINTER(None), c_int, c_int]
    mpi_write_cdoub_to_file.restype = None

    mpi_alltoallv_bytes = _libs["divERGe"].get("diverge_mpi_alltoallv_bytes", "cdecl")
    mpi_alltoallv_bytes.argtypes = [POINTER(None), POINTER(index_t), POINTER(index_t), POINTER(None), POINTER(index_t), POINTER(index_t), index_t]
    mpi_alltoallv_bytes.restype = None

    mpi_alltoallv_complex = _libs["divERGe"].get("diverge_mpi_alltoallv_complex", "cdecl")
    mpi_alltoallv_complex.argtypes = [POINTER(complex128_t), POINTER(c_int), POINTER(c_int), POINTER(complex128_t), POINTER(c_int), POINTER(c_int)]
    mpi_alltoallv_complex.restype = None

    mpi_allgatherv = _libs["divERGe"].get("diverge_mpi_allgatherv", "cdecl")
    mpi_allgatherv.argtypes = [POINTER(complex128_t), POINTER(c_int), POINTER(c_int)]
    mpi_allgatherv.restype = None

    mpi_max = _libs["divERGe"].get("diverge_mpi_max", "cdecl")
    mpi_max.argtypes = [POINTER(c_double)]
    mpi_max.restype = c_double

    mpi_bcast_bytes = _libs["divERGe"].get("diverge_mpi_bcast_bytes", "cdecl")
    mpi_bcast_bytes.argtypes = [POINTER(None), c_int, c_int]
    mpi_bcast_bytes.restype = None

    mpi_gather_double = _libs["divERGe"].get("diverge_mpi_gather_double", "cdecl")
    mpi_gather_double.argtypes = [POINTER(c_double), c_int, POINTER(c_double), c_int, c_int]
    mpi_gather_double.restype = None

    # Threading
    omp_num_threads = _libs["divERGe"].get("diverge_omp_num_threads", "cdecl")
    omp_num_threads.argtypes = None
    omp_num_threads.restype = c_int

    force_thread_limit = _libs["divERGe"].get("diverge_force_thread_limit", "cdecl")
    force_thread_limit.argtypes = [c_int]
    force_thread_limit.restype = None

    # MPI logging
    mpi_loglevel_set = _libs["divERGe"].get("mpi_loglevel_set", "cdecl")
    mpi_loglevel_set.argtypes = [c_int]
    mpi_loglevel_set.restype = None
    mpi_loglevel_get = _libs["divERGe"].get("mpi_loglevel_get", "cdecl")
    mpi_loglevel_get.argtypes = None
    mpi_loglevel_get.restype = c_int

    mpi_log_set_colors = _libs["divERGe"].get("mpi_log_set_colors", "cdecl")
    mpi_log_set_colors.argtypes = [c_int]
    mpi_log_set_colors.restype = None

    mpi_log_get_colors = _libs["divERGe"].get("mpi_log_get_colors", "cdecl")
    mpi_log_get_colors.argtypes = None
    mpi_log_get_colors.restype = c_int

    mpi_log_control = _libs["divERGe"].get("mpi_log_control", "cdecl")
    mpi_log_control.argtypes = [c_int]
    mpi_log_control.restype = None

    mpi_py_print = _libs["divERGe"].get("mpi_py_print", "cdecl")
    mpi_py_print.argtypes = [String]
    mpi_py_print.restype = None

    mpi_py_eprint = _libs["divERGe"].get("mpi_py_eprint", "cdecl")
    mpi_py_eprint.argtypes = [String]
    mpi_py_eprint.restype = None

    mpi_py_print_all = _libs["divERGe"].get("mpi_py_print_all", "cdecl")
    mpi_py_print_all.argtypes = [String]
    mpi_py_print_all.restype = None

    mpi_py_eprint_all = _libs["divERGe"].get("mpi_py_eprint_all", "cdecl")
    mpi_py_eprint_all.argtypes = [String]
    mpi_py_eprint_all.restype = None

    # Compilation Status
    compilation_status = _libs["divERGe"].get("diverge_compilation_status", "cdecl")
    compilation_status.argtypes = []
    compilation_status.restype = None

    compilation_status = _libs["divERGe"].get("diverge_compilation_status", "cdecl")
    compilation_status.argtypes = []
    compilation_status.restype = None

    compilation_status_mpi = _libs["divERGe"].get("diverge_compilation_status_mpi", "cdecl")
    compilation_status_mpi.argtypes = []
    compilation_status_mpi.restype = c_int
    compilation_status_cuda = _libs["divERGe"].get("diverge_compilation_status_cuda", "cdecl")
    compilation_status_cuda.argtypes = [String]
    compilation_status_cuda.restype = c_int
    compilation_status_version = _libs["divERGe"].get("diverge_compilation_status_version", "cdecl")
    compilation_status_version.argtypes = [String]
    compilation_status_version.restype = c_int
    compilation_status_numbers = _libs["divERGe"].get("diverge_compilation_status_numbers", "cdecl")
    compilation_status_numbers.argtypes = []
    compilation_status_numbers.restype = c_int

    # License
    license = _libs["divERGe"].get("diverge_license", "cdecl")
    license.argtypes = []
    license.restype = String

    license_print = _libs["divERGe"].get("diverge_license_print", "cdecl")
    license_print.argtypes = []
    license_print.restype = None

    # Symmetry Generator
    real_harmonics_t = c_int
    orb_s = 0
    orb_pm1 = 1
    orb_p_0 = 2
    orb_p_1 = 3
    orb_py = 1
    orb_pz = 2
    orb_px = 3
    orb_dm2 = 4
    orb_dm1 = 5
    orb_d0 = 6
    orb_d1 = 7
    orb_d2 = 8
    orb_dxy = 4
    orb_dyz = 5
    orb_dz2 = 6
    orb_dxz = 7
    orb_dx2y2 = 8
    orb_fm3 = 9
    orb_fm2 = 10
    orb_fm1 = 11
    orb_f_0 = 12
    orb_f_1 = 13
    orb_f_2 = 14
    orb_f_3 = 15
    orb_gm4 = 16
    orb_gm3 = 17
    orb_gm2 = 18
    orb_gm1 = 19
    orb_g_0 = 20
    orb_g_1 = 21
    orb_g_2 = 22
    orb_g_3 = 23
    orb_g_4 = 24
    class struct_sym_op_t(Structure):
        pass
    sym_op_t = struct_sym_op_t
    struct_sym_op_t.__slots__ = [
        'type',
        'normal_vector',
        'angle',
    ]
    struct_sym_op_t._fields_ = [
        ('type', c_char),
        ('normal_vector', c_double * int(3)),
        ('angle', c_double),
    ]

    class struct_site_descr_t(Structure):
        pass
    site_descr_t = struct_site_descr_t
    struct_site_descr_t.__slots__ = [
        'amplitude',
        'function',
        'n_functions',
        'xaxis',
        'zaxis',
    ]
    struct_site_descr_t._fields_ = [
        ('amplitude', complex128_t * int(MAX_ORBS_PER_SITE)),
        ('function', real_harmonics_t * int(MAX_ORBS_PER_SITE)),
        ('n_functions', index_t),
        ('xaxis', c_double * int(3*MAX_ORBS_PER_SITE)),
        ('zaxis', c_double * int(3*MAX_ORBS_PER_SITE)),
    ]

    generate_symm_trafo_ = _libs["divERGe"].get("diverge_generate_symm_trafo", "cdecl")
    generate_symm_trafo_.argtypes = [ index_t, c_voidp, index_t, c_voidp, index_t, c_voidp, c_voidp ]
    generate_symm_trafo_.restype = None

    def generate_symm_trafo( n_spin, orbs, syms ):
        r"""
        python version of the symmetry transformation

        :param n_spin: number of spins
        :param orbs: np.array( ..., dtype=site_descr_t )
        :param syms: np.array( ..., dtype=sym_op_t )

        :returns:
            * rs_trafo; (3,3) double array
            * orb_trafo; (n_spin*orbs.size, n_spin*orbs.size) :c:type:`complex128_t` array
        """
        rs_trafo = np.zeros( (3,3), dtype=np.float64 )
        orb_trafo = np.zeros( (n_spin*orbs.size, n_spin*orbs.size), dtype=np.complex128 )

        generate_symm_trafo_( n_spin, orbs.ctypes.data, orbs.size,
                             syms.ctypes.data, syms.size, rs_trafo.ctypes.data,
                             orb_trafo.ctypes.data )
        return rs_trafo, orb_trafo

    # Model

    # structures typedefs
    class struct_rs_hopping_t(Structure):
        pass
    rs_hopping_t = struct_rs_hopping_t

    class struct_rs_vertex_t(Structure):
        pass
    rs_vertex_t = struct_rs_vertex_t

    class struct_ph_vertex_t(Structure):
        pass
    ph_vertex_t = struct_ph_vertex_t

    class struct_mom_patching_t(Structure):
        pass
    mom_patching_t = struct_mom_patching_t

    class struct_model_t(Structure):
        pass
    model_t = struct_model_t

    class struct_internals_t(Structure):
        pass
    internals_t = struct_internals_t

    class struct_tu_formfactor_t(Structure):
        pass
    tu_formfactor_t = struct_tu_formfactor_t

    # function pointers for callbacks
    hamiltonian_generator_t = CFUNCTYPE(UNCHECKED(None), POINTER(model_t), POINTER(complex128_t))
    # greensfunction return values
    enum_greensfunc_op_t = c_int
    greensfunc_op_cpu = 0
    greensfunc_op_gpu = (greensfunc_op_cpu + 1)
    greensfunc_op_t = enum_greensfunc_op_t

    greensfunc_generator_t = CFUNCTYPE(UNCHECKED(greensfunc_op_t), POINTER(model_t), complex128_t, POINTER(gf_complex_t))

    channel_vertex_generator_t = CFUNCTYPE(UNCHECKED(c_int), POINTER(model_t), c_char, POINTER(complex128_t))

    full_vertex_generator_t = CFUNCTYPE(UNCHECKED(None), POINTER(model_t), index_t, index_t, index_t, POINTER(complex128_t))

    # structures
    struct_rs_hopping_t.__slots__ = [
        'R',
        'o1',
        'o2',
        's1',
        's2',
        't',
    ]
    struct_rs_hopping_t._fields_ = [
        ('R', index_t * int(3)),
        ('o1', index_t),
        ('o2', index_t),
        ('s1', index_t),
        ('s2', index_t),
        ('t', complex128_t),
    ]

    struct_rs_vertex_t.__slots__ = [
        'chan',
        'R',
        'o1',
        'o2',
        's1',
        's2',
        's3',
        's4',
        'V',
    ]
    struct_rs_vertex_t._fields_ = [
        ('chan', c_char),
        ('R', index_t * int(3)),
        ('o1', index_t),
        ('o2', index_t),
        ('s1', index_t),
        ('s2', index_t),
        ('s3', index_t),
        ('s4', index_t),
        ('V', complex128_t),
    ]

    struct_ph_vertex_t.__slots__ = [
        'mode',
        'R12',
        'o1',
        's1',
        'o2',
        's2',
        'OA',
        'RA',
        'RA_pos',
        'g',
    ]
    struct_ph_vertex_t._fields_ = [
        ('mode', c_char),
        ('R12', index_t * int(3)),
        ('o1', c_int),
        ('s1', c_int),
        ('o2', c_int),
        ('s2', c_int),
        ('OA', index_t),
        ('RA', c_int * int(3)),
        ('RA_pos', c_float * int(3)),
        ('g', complex128_t),
    ]

    struct_mom_patching_t.__slots__ = [
        'n_patches',
        'patches',
        'weights',
        'p_count',
        'p_displ',
        'p_map',
        'p_weights',
    ]
    struct_mom_patching_t._fields_ = [
        ('n_patches', index_t),
        ('patches', POINTER(index_t)),
        ('weights', POINTER(c_double)),
        ('p_count', POINTER(index_t)),
        ('p_displ', POINTER(index_t)),
        ('p_map', POINTER(index_t)),
        ('p_weights', POINTER(c_double)),
    ]

    struct_tu_formfactor_t.__slots__ = [
        'R',
        'ofrom',
        'oto',
        'd',
        'ffidx',
    ]
    struct_tu_formfactor_t._fields_ = [
        ('R', index_t * int(3)),
        ('ofrom', index_t),
        ('oto', index_t),
        ('d', c_double),
        ('ffidx', index_t),
    ]

    struct_model_t.__slots__ = [
        'name',
        'nk',
        'nkf',
        'patching',
        'n_ibz_path',
        'ibz_path',
        'n_orb',
        'lattice',
        'positions',
        'n_sym',
        'orb_symmetries',
        'rs_symmetries',
        'n_hop',
        'hop',
        'hfill',
        'SU2',
        'n_spin',
        'n_vert',
        'vert',
        'tu_ff',
        'n_tu_ff',
        'n_vert_chan',
        'vfill',
        'ffill',
        'gfill',
        'gproj',
        'data',
        'nbytes_data',
        'data_destructor',
        'internals',
    ]
    struct_model_t._fields_ = [
        ('name', c_char * int(MAX_NAME_LENGTH)),
        ('nk', index_t * int(3)),
        ('nkf', index_t * int(3)),
        ('patching', POINTER(struct_mom_patching_t)),
        ('n_ibz_path', index_t),
        ('ibz_path', (c_double * int(3)) * int(MAX_N_ORBS)),
        ('n_orb', index_t),
        ('lattice', (c_double * int(3)) * int(3)),
        ('positions', (c_double * int(3)) * int(MAX_N_ORBS)),
        ('n_sym', index_t),
        ('orb_symmetries', c_voidp),
        ('rs_symmetries', ((c_double * int(3)) * int(3)) * int(MAX_N_SYM)),
        ('n_hop', index_t),
        ('hop', c_voidp),
        ('hfill', hamiltonian_generator_t),
        ('SU2', c_int),
        ('n_spin', index_t),
        ('n_vert', index_t),
        ('vert', c_voidp),
        ('tu_ff', c_voidp),
        ('n_tu_ff', index_t),
        ('n_vert_chan', index_t * int(3)),
        ('vfill', channel_vertex_generator_t),
        ('ffill', full_vertex_generator_t),
        ('gfill', greensfunc_generator_t),
        ('gproj', greensfunc_generator_t),
        ('data', c_voidp),
        ('nbytes_data', index_t),
        ('data_destructor', CFUNCTYPE(UNCHECKED(None), c_voidp)),
        ('internals', POINTER(internals_t)),
    ]

    # function definitions
    diverge_hamilton_generator_default = _libs["divERGe"].get("diverge_hamilton_generator_default", "cdecl")
    diverge_hamilton_generator_default.argtypes = [POINTER(model_t), POINTER(complex128_t)]
    diverge_hamilton_generator_default.restype = None

    diverge_hamilton_generator_add = _libs["divERGe"].get("diverge_hamilton_generator_add", "cdecl")
    diverge_hamilton_generator_add.argtypes = [POINTER(model_t), POINTER(complex128_t)]
    diverge_hamilton_generator_add.restype = None

    diverge_greensfunc_generator_default = _libs["divERGe"].get("diverge_greensfunc_generator_default", "cdecl")
    diverge_greensfunc_generator_default.argtypes = [POINTER(model_t), complex128_t, POINTER(gf_complex_t)]
    diverge_greensfunc_generator_default.restype = greensfunc_op_t

    hamilton_generator_set_fftw_options = _libs["divERGe"].get("diverge_hamilton_generator_set_fftw_options", "cdecl")
    hamilton_generator_set_fftw_options.argtypes = [c_int]
    hamilton_generator_set_fftw_options.restype = None

    diverge_channel_vertex_generator_default = _libs["divERGe"].get("diverge_channel_vertex_generator_default", "cdecl")
    diverge_channel_vertex_generator_default.argtypes = [POINTER(model_t), c_char, POINTER(complex128_t)]
    diverge_channel_vertex_generator_default.restype = c_int

    model_init = _libs["divERGe"].get("diverge_model_init", "cdecl")
    model_init.argtypes = []
    model_init.restype = POINTER(model_t)

    read_fplo = _libs["divERGe"].get("diverge_read_fplo", "cdecl")
    read_fplo.argtypes = [String]
    read_fplo.restype = POINTER(model_t)

    read_W90_C = _libs["divERGe"].get("diverge_read_W90_C", "cdecl")
    read_W90_C.argtypes = [c_char_p,index_t,POINTER(index_t),POINTER(index_t)]
    read_W90_C.restype = c_void_p

    read_W90 = _libs["divERGe"].get("diverge_read_W90", "cdecl")
    read_W90.argtypes = [c_char_p,index_t,POINTER(index_t),POINTER(index_t)]
    read_W90.restype = c_void_p

    read_wout = _libs["divERGe"].get("diverge_read_wout", "cdecl")
    read_wout.argtypes = [String,c_voidp,c_voidp]
    read_wout.restype = c_voidp

    W90_apply_wsvec = _libs["divERGe"].get("diverge_W90_apply_wsvec", "cdecl")
    W90_apply_wsvec.argtypes = [c_voidp, c_voidp, c_int, String]
    W90_apply_wsvec.restype = c_voidp

    read_W90_model = _libs["divERGe"].get("diverge_read_W90_model", "cdecl")
    read_W90_model.argtypes = [String, String, String, index_t]
    read_W90_model.restype = POINTER(model_t)

    W90_READER_SWAP_ORBITALS = -2

    def read_W90_PY( fname, nspin, swap_orbitals = False ):
        """
        returns a numpy array of :c:struct:`rs_hopping_t` with the hoppings from
        W90 file. Wraps :c:func:`diverge_read_W90_C` s.t. no messy pointer stuff
        must be done manually from within python.

        :param fname: filename to read W90 data from (usually ..._hr.dat)
        :param nspin: default value 0 amounts to SU(2) symmetric model. if nspin != 0,
                abs(nspin) = (S+1/2)*2 with S the physical spin (i.e., for S=1/2 we
                have abs(nspin)=2). the sign determines whether the spin index is the
                one which increases memory slowly (negative) for fast (positive)
        """
        length = index_t()
        n_orb = index_t(0)
        if swap_orbitals:
            n_orb = index_t(W90_READER_SWAP_ORBITALS)
        ptr = POINTER(rs_hopping_t)
        ptr = read_W90( fname.encode('utf-8'), nspin, byref(length), byref(n_orb) )
        pts_ary = view_array( ptr, dtype=rs_hopping_t, shape=(np.array(length),) )
        pts_cpy = np.copy( pts_ary )
        mem_free( ptr )
        return pts_cpy

    rs_hopping_to_supercell = _libs["divERGe"].get("rs_hopping_to_supercell", "cdecl")
    rs_hopping_to_supercell.argtypes = [c_voidp, c_voidp]
    rs_hopping_to_supercell.restype = None

    rs_hopping_to_fractcell = _libs["divERGe"].get("rs_hopping_to_fractcell", "cdecl")
    rs_hopping_to_fractcell.argtypes = [c_voidp, c_voidp, c_voidp, c_voidp]
    rs_hopping_to_fractcell.restype = None

    rs_hopping_to_fractcell_mat = _libs["divERGe"].get("rs_hopping_to_fractcell_mat", "cdecl")
    rs_hopping_to_fractcell_mat.argtypes = [c_voidp, c_voidp]
    rs_hopping_to_fractcell_mat.restype = None

    model_to_supercell = _libs["divERGe"].get("diverge_model_to_supercell", "cdecl")
    model_to_supercell.argtypes = [c_voidp, c_voidp]
    model_to_supercell.restype = None

    model_to_fractcell = _libs["divERGe"].get("diverge_model_to_fractcell", "cdecl")
    model_to_fractcell.argtypes = [c_voidp, c_voidp, c_voidp, c_voidp]
    model_to_fractcell.restype = None

    model_to_fractcell_mat = _libs["divERGe"].get("diverge_model_to_fractcell_mat", "cdecl")
    model_to_fractcell_mat.argtypes = [c_voidp, c_voidp]
    model_to_fractcell_mat.restype = None

    supercell_set_sign = _libs["divERGe"].get("diverge_supercell_set_sign", "cdecl")
    supercell_set_sign.argtypes = [c_double]
    supercell_set_sign.restype = None

    supercell_swap_hop = _libs["divERGe"].get("diverge_supercell_swap_hop", "cdecl")
    supercell_swap_hop.argtypes = []
    supercell_swap_hop.restype = c_int

    class supercell_configure_t(Structure):
        pass
    supercell_configure_t.__slots__ = [
        'sign',
        'swap',
    ]
    supercell_configure_t._fields_ = [
        ('sign', c_float),
        ('swap', c_int),
    ]
    supercell_configure = _libs["divERGe"].get("diverge_supercell_configure", "cdecl")
    supercell_configure.argtypes = [supercell_configure_t]
    supercell_configure.restype = supercell_configure_t

    model_ham2hop = _libs["divERGe"].get("diverge_model_ham2hop", "cdecl")
    model_ham2hop.argtypes = [POINTER(model_t), c_double, c_voidp]
    model_ham2hop.restype = c_voidp
    model_ham2hop_fg = _libs["divERGe"].get("diverge_model_ham2hop_fg", "cdecl")
    model_ham2hop_fg.argtypes = [POINTER(model_t), c_double, c_double, c_voidp, c_voidp]
    model_ham2hop_fg.restype = c_voidp
    model_ham2hop_swap_orbs = _libs["divERGe"].get("diverge_model_ham2hop_swap_orbs", "cdecl")
    model_ham2hop_swap_orbs.argtypes = []
    model_ham2hop_swap_orbs.restype = c_int

    linspace = _libs["divERGe"].get("diverge_linspace", "cdecl")
    linspace.argtypes = [c_double, c_double, index_t]
    linspace.restype = c_voidp
    filling_to_energy = _libs["divERGe"].get("diverge_filling_to_energy", "cdecl")
    filling_to_energy.argtypes = [POINTER(model_t), c_voidp, index_t, c_voidp, index_t]
    filling_to_energy.restype = c_voidp
    energy_fill_gaps = _libs["divERGe"].get("diverge_energy_fill_gaps", "cdecl")
    energy_fill_gaps.argtypes = [c_voidp, c_voidp, c_double]
    energy_fill_gaps.restype = c_voidp
    model_dos = _libs["divERGe"].get("diverge_model_dos", "cdecl")
    model_dos.argtypes = [POINTER(model_t), c_voidp, index_t, c_voidp, index_t, c_double]
    model_dos.restype = c_voidp
    model_ldos = _libs["divERGe"].get("diverge_model_ldos", "cdecl")
    model_ldos.argtypes = [POINTER(model_t), c_voidp, c_voidp, index_t, c_voidp, index_t, c_double]
    model_ldos.restype = c_voidp
    dos_set_eta_factor = _libs["divERGe"].get("diverge_dos_set_eta_factor", "cdecl")
    dos_set_eta_factor.argtypes = [c_double]
    dos_set_eta_factor.restype = None
    dos_use_gpu = _libs["divERGe"].get("diverge_dos_use_gpu", "cdecl")
    dos_use_gpu.argtypes = [c_int]
    dos_use_gpu.restype = None

    hartree_fock_init = _libs["divERGe"].get("diverge_hartree_fock_init", "cdecl")
    hartree_fock_init.argtypes = [POINTER(model_t), c_double, String]
    hartree_fock_init.restype = c_voidp
    hartree_fock_normalize_configure = _libs["divERGe"].get("diverge_hartree_fock_normalize_configure", "cdecl")
    hartree_fock_normalize_configure.argtypes = [c_int]
    hartree_fock_normalize_configure.restype = c_int
    hartree_fock_step = _libs["divERGe"].get("diverge_hartree_fock_step", "cdecl")
    hartree_fock_step.argtypes = [c_voidp, c_double]
    hartree_fock_step.restype = None
    hartree_fock_normalize_sigma = _libs["divERGe"].get("diverge_hartree_fock_normalize_sigma", "cdecl")
    hartree_fock_normalize_sigma.argtypes = [c_voidp]
    hartree_fock_normalize_sigma.restype = None
    hartree_fock_get_sigma = _libs["divERGe"].get("diverge_hartree_fock_get_sigma", "cdecl")
    hartree_fock_get_sigma.argtypes = [c_voidp]
    hartree_fock_get_sigma.restype = c_voidp
    hartree_fock_get_sigma_prev = _libs["divERGe"].get("diverge_hartree_fock_get_sigma_prev", "cdecl")
    hartree_fock_get_sigma_prev.argtypes = [c_voidp]
    hartree_fock_get_sigma_prev.restype = c_voidp
    hartree_fock_get_E_tot = _libs["divERGe"].get("diverge_hartree_fock_get_E_tot", "cdecl")
    hartree_fock_get_E_tot.argtypes = [c_voidp]
    hartree_fock_get_E_tot.restype = c_double
    hartree_fock_free = _libs["divERGe"].get("diverge_hartree_fock_free", "cdecl")
    hartree_fock_free.argtypes = [c_voidp]
    hartree_fock_free.restype = None

    fukui = _libs["divERGe"].get("diverge_fukui", "cdecl")
    fukui.argtypes = [POINTER(model_t), c_voidp, index_t, c_voidp]
    fukui.restype = c_voidp

    fukui_non_abelian = _libs["divERGe"].get("diverge_fukui_non_abelian", "cdecl")
    fukui_non_abelian.argtypes = [POINTER(model_t), c_voidp, index_t, c_voidp, c_voidp, index_t]
    fukui_non_abelian.restype = c_voidp

    qgt = _libs["divERGe"].get("diverge_qgt", "cdecl")
    qgt.argtypes = [POINTER(model_t), c_voidp, index_t, c_voidp, c_voidp, index_t, c_int]
    qgt.restype = c_voidp

    qgt_tensor = _libs["divERGe"].get("diverge_qgt_tensor", "cdecl")
    qgt_tensor.argtypes = [POINTER(model_t), c_voidp, index_t, c_voidp, c_voidp, index_t, c_int]
    qgt_tensor.restype = c_voidp

    model_ham_at_kcidx = _libs["divERGe"].get("diverge_model_ham_at_kcidx", "cdecl")
    model_ham_at_kcidx.argtypes = [POINTER(model_t), index_t, c_voidp]
    model_ham_at_kcidx.restype = None

    model_ham_at_kfidx = _libs["divERGe"].get("diverge_model_ham_at_kfidx", "cdecl")
    model_ham_at_kfidx.argtypes = [POINTER(model_t), index_t, c_voidp]
    model_ham_at_kfidx.restype = None

    model_ham_at_kpt = _libs["divERGe"].get("diverge_model_ham_at_kpt", "cdecl")
    model_ham_at_kpt.argtypes = [POINTER(model_t), c_voidp, c_voidp]
    model_ham_at_kpt.restype = None

    unique_distances = _libs["divERGe"].get("diverge_model_unique_distances", "cdecl")
    unique_distances.argtypes = [POINTER(model_t), c_int, c_int]
    unique_distances.restype = c_voidp

    unique_distances_set_precision = _libs["divERGe"].get("diverge_model_unique_distances_set_precision", "cdecl")
    unique_distances_set_precision.argtypes = [c_double]
    unique_distances_set_precision.restype = None

    unique_distances_length = _libs["divERGe"].get("diverge_model_unique_distances_length", "cdecl")
    unique_distances_length.argtypes = [c_voidp]
    unique_distances_length.restype = index_t

    kmesh_to_bands = _libs["divERGe"].get("diverge_kmesh_to_bands", "cdecl")
    kmesh_to_bands.argtypes = [POINTER(model_t), POINTER(POINTER(index_t)), POINTER(index_t)]
    kmesh_to_bands.restype = POINTER(index_t)

    def kmesh_to_bands_PY( model, crs=False ):
        """
        get the ipz_path indices of a :c:struct:`diverge_model_t` in a pythonic
        way, wrapping both :c:func:`diverge_kmesh_to_bands` and
        :c:func:`diverge_kmesh_to_bands_crs`.

        :param model: diverge model structure
        :param crs: use the coarse mesh?

        :return: a tuple ``(n_per_segment, pts, n_pts)``, where
                 ``n_per_segment`` is the number of indices per ibz_path
                 segment, ``pts`` is the array of all indices, and ``n_pts`` the
                 length of ``pts``.
        :rtype: (numpy array of type :c:type:`index_t`, numpy array of type
                :c:type:`index_t`, integer)
        """
        pts_ptr, n_pts_ptr = POINTER(index_t)(), index_t()
        n_per_segment_ptr = POINTER(index_t)
        if crs:
            n_per_segment_ptr = kmesh_to_bands_crs( model, byref(pts_ptr), byref(n_pts_ptr))
        else:
            n_per_segment_ptr = kmesh_to_bands( model, byref(pts_ptr), byref(n_pts_ptr))
        n_per_segment = view_array( n_per_segment_ptr, dtype=index_t, shape=(model.contents.n_ibz_path-1,) )
        pts = view_array( pts_ptr, dtype=index_t, shape=(n_pts_ptr.value,) )

        n_per_segment = np.copy( n_per_segment )
        pts = np.copy( pts )
        mem_free( n_per_segment_ptr )
        mem_free( pts_ptr )

        return n_per_segment, pts, n_pts_ptr.value

    kmesh_to_bands_crs = _libs["divERGe"].get("diverge_kmesh_to_bands_crs", "cdecl")
    kmesh_to_bands_crs.argtypes = [POINTER(model_t), POINTER(POINTER(index_t)), POINTER(index_t)]
    kmesh_to_bands_crs.restype = POINTER(index_t)

    kmesh_to_bands_set_zero = _libs["divERGe"].get("diverge_kmesh_to_bands_set_zero", "cdecl")
    kmesh_to_bands_set_zero.argtypes = [c_double]
    kmesh_to_bands_set_zero.restype = c_double

    model_free = _libs["divERGe"].get("diverge_model_free", "cdecl")
    model_free.argtypes = [POINTER(model_t)]
    model_free.restype = None

    model_free_set_options = _libs["divERGe"].get("diverge_model_free_set_options", "cdecl")
    model_free_set_options.argtypes = [POINTER(model_t), c_int, c_int, c_int]
    model_free_set_options.restype = None

    # Memory allocation routines
    mem_alloc_rs_hopping_t = _libs["divERGe"].get("diverge_mem_alloc_rs_hopping_t", "cdecl")
    mem_alloc_rs_hopping_t.argtypes = [index_t]
    mem_alloc_rs_hopping_t.restype = POINTER(rs_hopping_t)

    mem_alloc_rs_vertex_t = _libs["divERGe"].get("diverge_mem_alloc_rs_vertex_t", "cdecl")
    mem_alloc_rs_vertex_t.argtypes = [index_t]
    mem_alloc_rs_vertex_t.restype = POINTER(rs_vertex_t)

    mem_alloc_tu_formfactor_t = _libs["divERGe"].get("diverge_mem_alloc_tu_formfactor_t", "cdecl")
    mem_alloc_tu_formfactor_t.argtypes = [index_t]
    mem_alloc_tu_formfactor_t.restype = POINTER(tu_formfactor_t)

    mem_alloc_complex128_t = _libs["divERGe"].get("diverge_mem_alloc_complex128_t", "cdecl")
    mem_alloc_complex128_t.argtypes = [index_t]
    mem_alloc_complex128_t.restype = POINTER(c_double)

    mem_alloc = _libs["divERGe"].get("diverge_mem_alloc", "cdecl")
    mem_alloc.argtypes = [index_t]
    mem_alloc.restype = c_voidp

    mem_free = _libs["divERGe"].get("diverge_mem_free", "cdecl")
    mem_free.argtypes = [POINTER(None)]
    mem_free.restype = None

    # Model validation and internals
    model_validate = _libs["divERGe"].get("diverge_model_validate", "cdecl")
    model_validate.argtypes = [POINTER(model_t)]
    model_validate.restype = c_int

    model_internals_common = _libs["divERGe"].get("diverge_model_internals_common", "cdecl")
    model_internals_common.argtypes = [POINTER(model_t)]
    model_internals_common.restype = None

    model_internals_common_set_symmbound = _libs["divERGe"].get("diverge_model_internals_common_set_symmbound", "cdecl")
    model_internals_common_set_symmbound.argtypes = [c_double]
    model_internals_common_set_symmbound.restype = c_double

    model_internals_grid = _libs["divERGe"].get("diverge_model_internals_grid", "cdecl")
    model_internals_grid.argtypes = [POINTER(model_t)]
    model_internals_grid.restype = None

    model_internals_patch = _libs["divERGe"].get("diverge_model_internals_patch", "cdecl")
    model_internals_patch.argtypes = [POINTER(model_t), index_t]
    model_internals_patch.restype = None

    model_internals_patch_fg = _libs["divERGe"].get("diverge_model_internals_patch_fg", "cdecl")
    model_internals_patch_fg.argtypes = [POINTER(model_t), index_t, index_t, index_t, c_voidp, index_t]
    model_internals_patch_fg.restype = None

    model_internals_reset = _libs["divERGe"].get("diverge_model_internals_reset", "cdecl")
    model_internals_reset.argtypes = [POINTER(model_t)]
    model_internals_reset.restype = None

    max_dist_iobi = _libs["divERGe"].get("diverge_max_dist_iobi", "cdecl")
    max_dist_iobi.argtypes = None
    max_dist_iobi.restype = c_double

    model_ibz_path_skip_segment = _libs["divERGe"].get("diverge_model_ibz_path_skip_segment", "cdecl")
    model_ibz_path_skip_segment.argtypes = None
    model_ibz_path_skip_segment.restype = c_double

    model_internals_tu = _libs["divERGe"].get("diverge_model_internals_tu", "cdecl")
    model_internals_tu.argtypes = [POINTER(model_t), c_double]
    model_internals_tu.restype = None

    model_internals_tu_phonons = _libs["divERGe"].get("diverge_model_internals_tu_phonons", "cdecl")
    model_internals_tu_phonons.argtypes = [POINTER(model_t), c_double,
                                           c_voidp, index_t, c_voidp, index_t]
    model_internals_tu_phonons.restype = POINTER(model_t)

    phonons_asr = _libs["divERGe"].get("diverge_phonons_asr", "cdecl")
    phonons_asr.argtypes = [c_voidp, c_voidp]
    phonons_asr.restype = c_voidp

    phonons_asr_n_orb = _libs["divERGe"].get("diverge_phonons_asr_n_orb", "cdecl")
    phonons_asr_n_orb.argtypes = [c_voidp, c_voidp, index_t]
    phonons_asr_n_orb.restype = c_voidp

    phonons_asr_n_orb_massdiv = _libs["divERGe"].get("diverge_phonons_asr_n_orb_massdiv", "cdecl")
    phonons_asr_n_orb_massdiv.argtypes = [c_voidp, c_voidp, index_t, c_voidp]
    phonons_asr_n_orb_massdiv.restype = c_voidp

    phonons_apply_asr = _libs["divERGe"].get("diverge_phonons_apply_asr", "cdecl")
    phonons_apply_asr.argtypes = [POINTER(model_t)]
    phonons_apply_asr.restype = None

    phonons_apply_sgnsqrt = _libs["divERGe"].get("diverge_phonons_apply_sgnsqrt", "cdecl")
    phonons_apply_sgnsqrt.argtypes = [POINTER(model_t)]
    phonons_apply_sgnsqrt.restype = c_voidp

    phonons_get_g = _libs["divERGe"].get("diverge_phonons_get_g", "cdecl")
    phonons_get_g.argtypes = [POINTER(model_t), c_int]
    phonons_get_g.restype = c_voidp

    phonons_get_g_dim = _libs["divERGe"].get("diverge_phonons_get_g_dim", "cdecl")
    phonons_get_g_dim.argtypes = [POINTER(model_t), c_voidp]
    phonons_get_g_dim.restype = None

    class refinement_t(Structure):
        pass
    refinement_t.__slots__ = [ 'kf_idx', 'weight' ]
    refinement_t._fields_ = [ ('kf_idx', index_t), ('weight', c_double) ]

    phonons_get_refine = _libs["divERGe"].get("diverge_phonons_get_refine", "cdecl")
    phonons_get_refine.argtypes = [POINTER(model_t), c_voidp]
    phonons_get_refine.restype = c_voidp

    phonons_change_regulator = _libs["divERGe"].get("diverge_phonons_change_regulator", "cdecl")
    phonons_change_regulator.argtypes = [c_double]
    phonons_change_regulator.restype = c_double

    phonons_asr_vertex = _libs["divERGe"].get("diverge_phonons_asr_vertex", "cdecl")
    phonons_asr_vertex.argtypes = [c_voidp, c_voidp]
    phonons_asr_vertex.restype = c_voidp

    phonons_asr_vertex_n_orb = _libs["divERGe"].get("diverge_phonons_asr_vertex_n_orb", "cdecl")
    phonons_asr_vertex_n_orb.argtypes = [c_voidp, c_voidp, index_t]
    phonons_asr_vertex_n_orb.restype = c_voidp

    phonons_asr_vertex_n_orb_massdiv = _libs["divERGe"].get("diverge_phonons_asr_vertex_n_orb_massdiv", "cdecl")
    phonons_asr_vertex_n_orb_massdiv.argtypes = [c_voidp, c_voidp, index_t, c_voidp]
    phonons_asr_vertex_n_orb_massdiv.restype = c_voidp

    phonons_enable_refinement = _libs["divERGe"].get("diverge_phonons_enable_refinement", "cdecl")
    phonons_enable_refinement.argtypes = [POINTER(model_t), c_int, c_double]
    phonons_enable_refinement.restype = c_double

    class wigner_config_t(Structure):
        pass
    wigner_config_t.__slots__ = [
        'nsc',
        'sgn',
        'eps',
        'dim',
        'apply_asr',
        'apply_ndegen',
        'apply_massdiv',
        'apply_rydberg',
    ]
    wigner_config_t._fields_ = [
        ('nsc', index_t),
        ('sgn', c_int),
        ('eps', c_double),
        ('dim', c_int),
        ('apply_asr', c_int),
        ('apply_ndegen', c_int),
        ('apply_massdiv', c_int),
        ('apply_rydberg', c_int),
    ]
    wigner_config_defaults_CPP = _libs["divERGe"].get("diverge_wigner_config_defaults_CPP")
    wigner_config_defaults_CPP.argtypes = []
    wigner_config_defaults_CPP.restype = wigner_config_t

    WIGNER_CONFIG_APPLY_ASR_HOPPINGS = 0x1
    WIGNER_CONFIG_APPLY_ASR_VERTICES = 0x2
    WIGNER_CONFIG_APPLY_ASR_MASSDIV_H = 0x4
    WIGNER_CONFIG_APPLY_ASR_MASSDIV_V = 0x8

    WIGNER_CONFIG_APPLY_RYDBERG_2_IFC = 0x1
    WIGNER_CONFIG_APPLY_RYDBERG_3_2_G = 0x2

    phonons_read_ifc = _libs["divERGe"].get("diverge_phonons_read_ifc", "cdecl")
    phonons_read_ifc.argtypes = [String, c_voidp]
    phonons_read_ifc.restype = POINTER(model_t)

    phonons_read_elph = _libs["divERGe"].get("diverge_phonons_read_elph", "cdecl")
    phonons_read_elph.argtypes = [String, String, c_voidp, c_double, c_voidp, c_int]
    phonons_read_elph.restype = c_voidp

    phonons_model_get_masses = _libs["divERGe"].get("diverge_phonons_model_get_masses", "cdecl")
    phonons_model_get_masses.argtypes = [POINTER(model_t)]
    phonons_model_get_masses.restype = c_voidp

    phonons_read_ifc_and_elph = _libs["divERGe"].get("diverge_phonons_read_ifc_and_elph", "cdecl")
    phonons_read_ifc_and_elph.argtypes = [String, String, String, c_double, c_voidp]
    phonons_read_ifc_and_elph.restype = POINTER(model_t)

    #Batched eigensolver
    batched_eigen_r = _libs["divERGe"].get("batched_eigen_r", "cdecl")
    batched_eigen_r.argtypes = [POINTER(index_t), index_t, POINTER(complex128_t), POINTER(c_double), index_t, index_t]
    batched_eigen_r.restype = None

    class ArgUnion(Union):
        _fields_ = [("np_ibz", index_t),
                    ("max_dist", c_double)]
    model_internals_any_ = _libs["divERGe"].get("diverge_model_internals_any", "cdecl")
    model_internals_any_.argtypes = [POINTER(model_t), String, ArgUnion]
    model_internals_any_.restype = None
    def model_internals_any_PY( model, mode, np_ibz=None, max_dist=None ):
        """
        wraps :c:func:`diverge_model_internals_any` with varargs substituted by
        kwargs; np_ibz or max_dist.
        """
        arg = ArgUnion()
        if not np_ibz is None:
            arg.np_ibz = np_ibz
        if not max_dist is None:
            arg.max_dist = max_dist
        model_internals_any_( model, mode, arg )

    model_internals_get_E = _libs["divERGe"].get("diverge_model_internals_get_E", "cdecl")
    model_internals_get_E.argtypes = [POINTER(model_t)]
    model_internals_get_E.restype = POINTER(c_double)

    model_internals_get_U = _libs["divERGe"].get("diverge_model_internals_get_U", "cdecl")
    model_internals_get_U.argtypes = [POINTER(model_t)]
    model_internals_get_U.restype = POINTER(complex128_t)

    model_internals_get_H = _libs["divERGe"].get("diverge_model_internals_get_H", "cdecl")
    model_internals_get_H.argtypes = [POINTER(model_t)]
    model_internals_get_H.restype = POINTER(complex128_t)

    model_internals_get_kmesh = _libs["divERGe"].get("diverge_model_internals_get_kmesh", "cdecl")
    model_internals_get_kmesh.argtypes = [POINTER(model_t)]
    model_internals_get_kmesh.restype = POINTER(c_double)

    model_internals_get_kfmesh = _libs["divERGe"].get("diverge_model_internals_get_kfmesh", "cdecl")
    model_internals_get_kfmesh.argtypes = [POINTER(model_t)]
    model_internals_get_kfmesh.restype = POINTER(c_double)

    model_internals_get_greens = _libs["divERGe"].get("diverge_model_internals_get_greens", "cdecl")
    model_internals_get_greens.argtypes = [POINTER(model_t)]
    model_internals_get_greens.restype = POINTER(gf_complex_t)

    model_internals_get_dim = _libs["divERGe"].get("diverge_model_internals_get_dim", "cdecl")
    model_internals_get_dim.argtypes = [POINTER(model_t)]
    model_internals_get_dim.restype = index_t

    model_internals_get_rlattice = _libs["divERGe"].get("diverge_model_internals_get_rlattice", "cdecl")
    model_internals_get_rlattice.argtypes = [POINTER(model_t)]
    model_internals_get_rlattice.restype = lattice_t

    # Filling
    model_get_filling = _libs["divERGe"].get("diverge_model_get_filling", "cdecl")
    model_get_filling.argtypes = [POINTER(model_t), POINTER(c_double), index_t]
    model_get_filling.restype = c_double

    model_set_filling = _libs["divERGe"].get("diverge_model_set_filling", "cdecl")
    model_set_filling.argtypes = [POINTER(model_t), POINTER(c_double), index_t, c_double]
    model_set_filling.restype = c_double

    model_set_chempot = _libs["divERGe"].get("diverge_model_set_chempot", "cdecl")
    model_set_chempot.argtypes = [POINTER(model_t), POINTER(c_double), index_t, c_double]
    model_set_chempot.restype = None

    # Flow step
    class struct_flow_step_t(Structure):
        pass
    flow_step_t = struct_flow_step_t

    # and timing
    class struct_timing_t(Structure):
        pass
    timing_t = struct_timing_t
    struct_timing_t.__slots__ = [ 't', 'nam', ]
    struct_timing_t._fields_ = [ ('t', c_double), ('nam', c_char*int(56)) ]

    flow_step_init = _libs["divERGe"].get("diverge_flow_step_init", "cdecl")
    flow_step_init.argtypes = [POINTER(model_t), String, String]
    flow_step_init.restype = POINTER(flow_step_t)

    flow_step_set_interchannel = _libs["divERGe"].get("diverge_flow_step_set_interchannel", "cdecl")
    flow_step_set_interchannel.argtypes = [POINTER(flow_step_t), String]
    flow_step_set_interchannel.restype = None

    flow_step_init_any = _libs["divERGe"].get("diverge_flow_step_init_any", "cdecl")
    flow_step_init_any.argtypes = [POINTER(model_t), String]
    flow_step_init_any.restype = POINTER(flow_step_t)

    flow_step_vertmax = _libs["divERGe"].get("diverge_flow_step_vertmax", "cdecl")
    flow_step_vertmax.argtypes = [POINTER(flow_step_t), c_voidp]
    flow_step_vertmax.restype = None

    flow_step_vertmax_r = _libs["divERGe"].get("diverge_flow_step_vertmax_r", "cdecl")
    flow_step_vertmax_r.argtypes = [POINTER(flow_step_t), c_voidp]
    flow_step_vertmax_r.restype = c_double

    flow_step_loopmax = _libs["divERGe"].get("diverge_flow_step_loopmax", "cdecl")
    flow_step_loopmax.argtypes = [POINTER(flow_step_t), c_voidp]
    flow_step_loopmax.restype = None

    flow_step_chanmax = _libs["divERGe"].get("diverge_flow_step_chanmax", "cdecl")
    flow_step_chanmax.argtypes = [POINTER(flow_step_t), c_voidp]
    flow_step_chanmax.restype = None

    flow_step_eigchan = _libs["divERGe"].get("diverge_flow_step_eigchan", "cdecl")
    flow_step_eigchan.argtypes = [POINTER(flow_step_t), c_char, c_int]
    flow_step_eigchan.restype = c_double

    FLOW_STEP_EIGCHAN_PITER_ARPACK = (-c_uint(-1).value)//2
    FLOW_STEP_EIGCHAN_PITER_FROM_STEP = FLOW_STEP_EIGCHAN_PITER_ARPACK + 1
    FLOW_STEP_EIGCHAN_PITER_ITERATIVE_SVD = DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_SVD
    FLOW_STEP_EIGCHAN_PITER_ITERATIVE_PITER = DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_PITER
    FLOW_STEP_EIGCHAN_PITER_ITERATIVE_ARPACK = DIVERGE_FLOW_STEP_EIGCHAN_PITER_ITERATIVE_ARPACK

    flow_step_euler = _libs["divERGe"].get("diverge_flow_step_euler", "cdecl")
    flow_step_euler.argtypes = [POINTER(flow_step_t), c_double, c_double]
    flow_step_euler.restype = None

    flow_step_niter = _libs["divERGe"].get("diverge_flow_step_niter", "cdecl")
    flow_step_niter.argtypes = [POINTER(flow_step_t)]
    flow_step_niter.restype = index_t

    flow_step_ntimings = _libs["divERGe"].get("diverge_flow_step_ntimings", "cdecl")
    flow_step_ntimings.argtypes = [POINTER(flow_step_t)]
    flow_step_ntimings.restype = index_t

    flow_step_timings = _libs["divERGe"].get("diverge_flow_step_timings", "cdecl")
    flow_step_timings.argtypes = [POINTER(flow_step_t)]
    flow_step_timings.restype = POINTER(timing_t)

    def flow_step_timings_PY( step ):
        ts = flow_step_timings( step )
        nt = flow_step_ntimings( step )
        if ts:
            return view_array( ctypes.cast(ts, c_voidp), shape=(nt,), dtype=[('t','f8'), ('nam','S56')] )
        else:
            return None

    flow_step_timing = _libs["divERGe"].get("diverge_flow_step_timing", "cdecl")
    flow_step_timing.argtypes = [POINTER(flow_step_t), index_t]
    flow_step_timing.restype = c_double

    flow_step_timing_descr = _libs["divERGe"].get("diverge_flow_step_timing_descr", "cdecl")
    flow_step_timing_descr.argtypes = [POINTER(flow_step_t), index_t]
    flow_step_timing_descr.restype = c_char_p

    flow_step_lambda = _libs["divERGe"].get("diverge_flow_step_lambda", "cdecl")
    flow_step_lambda.argtypes = [POINTER(flow_step_t)]
    flow_step_lambda.restype = c_double

    flow_step_dlambda = _libs["divERGe"].get("diverge_flow_step_dlambda", "cdecl")
    flow_step_dlambda.argtypes = [POINTER(flow_step_t)]
    flow_step_dlambda.restype = c_double

    flow_step_free = _libs["divERGe"].get("diverge_flow_step_free", "cdecl")
    flow_step_free.argtypes = [POINTER(flow_step_t)]
    flow_step_free.restype = None

    # Vertex Storage #TODO incomplete
    class struct_vertex_storage_t(Structure):
        pass
    vertex_storage_t = struct_vertex_storage_t
    vertex_storage_init = _libs["divERGe"].get("vertex_storage_init", "cdecl")
    vertex_storage_init.argtypes = [POINTER(flow_step_t), c_char, c_voidp, index_t]
    vertex_storage_init.restype = POINTER(vertex_storage_t)

    vertex_storage_snap = _libs["divERGe"].get("vertex_storage_snap", "cdecl")
    vertex_storage_snap.argtypes = [POINTER(vertex_storage_t)]
    vertex_storage_snap.restype = None

    vertex_storage_lsnap = _libs["divERGe"].get("vertex_storage_lsnap", "cdecl")
    vertex_storage_lsnap.argtypes = [POINTER(vertex_storage_t), c_double]
    vertex_storage_lsnap.restype = None

    vertex_storage_free = _libs["divERGe"].get("vertex_storage_free", "cdecl")
    vertex_storage_free.argtypes = [POINTER(vertex_storage_t)]
    vertex_storage_free.restype = None

    vertex_storage_to_file = _libs["divERGe"].get("vertex_storage_to_file", "cdecl")
    vertex_storage_to_file.argtypes = [POINTER(vertex_storage_t), String]
    vertex_storage_to_file.restype = None

    class struct_flow_step_vertex_t(Structure):
        pass
    flow_step_vertex_t = struct_flow_step_vertex_t
    struct_flow_step_vertex_t.__slots__ = [
        'ary',
        'q_0',
        'q_1',
        'nk',
        'n_orbff',
        'n_spin',
        'backend',
        'channel'
    ]
    struct_flow_step_vertex_t._fields_ = [
        ('ary', POINTER(complex128_t)),
        ('q_0', index_t),
        ('q_1', index_t),
        ('nk', index_t),
        ('n_orbff', index_t),
        ('n_spin', index_t),
        ('backend', c_char),
        ('channel', c_char)
    ]
    flow_step_vertex = _libs["divERGe"].get("diverge_flow_step_vertex")
    flow_step_vertex.argtypes = [POINTER(flow_step_t), c_char]
    flow_step_vertex.restype = struct_flow_step_vertex_t

    tu_projection_hook_t = CFUNCTYPE(UNCHECKED(None), flow_step_vertex_t, c_voidp)
    flow_step_set_projection_hook = _libs["divERGe"].get("diverge_flow_step_set_projection_hook", "cdecl")
    flow_step_set_projection_hook.argtypes = [POINTER(flow_step_t), tu_projection_hook_t, c_voidp]
    flow_step_set_projection_hook.restype = None

    def flow_step_loop_PY( step, which='lm', full_bz=False ):
        r"""
        Lambda-integrated bare bubble of the TU backend; the objects whose
        maxima are reported by :c:func:`diverge_flow_step_loopmax` as Lp/Lm.

        :param step: flow step handle
        :param which: ``'lp'`` (particle-particle) or ``'lm'`` (particle-hole)
        :param full_bz: if ``False`` (default), return the symmetry-reduced,
                        MPI-local slice without copying overhead. If ``True``,
                        reconstruct to the full BZ on every rank (allocates and
                        frees a ``nk*(n_orbff*n_spin**2)**2`` buffer internally).

        :return: ``(L, q_full)``. ``L`` has shape ``(nq, n_orbff, n_orbff,
                 n_spin, n_spin, n_spin, n_spin)`` indexed
                 ``[q, mo1, mo3, s1, s2, s3, s4]`` with canonical leg labels;
                 for ``'lm'`` this is :math:`L_{1234}=G_{13}G_{24}`, with ``mo1``
                 the bond spanning legs (1,4) and ``mo3`` the bond spanning
                 legs (3,2). ``q_full`` gives the coarse-mesh index of each
                 stored q.
        :rtype: (numpy array of complex128, numpy array of int64)
        """
        chan = { ('lp', False): b'3', ('lm', False): b'4',
                 ('lp', True ): b'5', ('lm', True ): b'6' }[(which, full_bz)]
        v = flow_step_vertex( step, chan )
        if v.backend == b'I':
            raise RuntimeError( f"loop '{which}' not available" )
        ns, nf = v.n_spin, v.n_orbff

        if full_bz:
            nk  = v.nk
            ary = view_array( v.ary, dtype=np.complex128,
                              shape=(ns, ns, nf, ns, ns, nf, nk) )
            L   = np.ascontiguousarray( ary.transpose(6, 5, 2, 4, 3, 1, 0) )
            mem_free( v.ary )
            q_full = np.arange( nk, dtype=np.int64 )
        else:
            nq  = v.q_1 - v.q_0
            ary = view_array( v.ary, dtype=np.complex128,
                              shape=(nq, ns, ns, nf, ns, ns, nf) )
            perm = (0, 6, 3, 5, 4, 2, 1) if which == 'lp' else (0, 6, 3, 5, 1, 2, 4)
            L   = np.ascontiguousarray( ary.transpose(*perm) )
            n_ibz  = flow_step_n_ibz( step )
            ibz    = view_array( flow_step_ibz(step), dtype=np.int64, shape=(n_ibz,) )
            q_full = np.copy( ibz[v.q_0:v.q_1] )

        return L, q_full


    flow_step_mi_to_tuffidx = _libs["divERGe"].get("diverge_flow_step_mi_to_tuffidx")
    flow_step_mi_to_tuffidx.argtypes = [POINTER(flow_step_t)]
    flow_step_mi_to_tuffidx.restype = POINTER(index_t)

    flow_step_tuffidx_to_mi = _libs["divERGe"].get("diverge_flow_step_tuffidx_to_mi")
    flow_step_tuffidx_to_mi.argtypes = [POINTER(flow_step_t)]
    flow_step_tuffidx_to_mi.restype = POINTER(index_t)

    flow_step_ibz = _libs["divERGe"].get("diverge_flow_step_ibz")
    flow_step_ibz.argtypes = [POINTER(flow_step_t)]
    flow_step_ibz.restype = POINTER(index_t)

    flow_step_n_ibz = _libs["divERGe"].get("diverge_flow_step_n_ibz")
    flow_step_n_ibz.argtypes = [POINTER(flow_step_t)]
    flow_step_n_ibz.restype = index_t

    flow_step_attach_rpa = _libs["divERGe"].get("diverge_flow_step_attach_rpa")
    flow_step_attach_rpa.argtypes = [POINTER(flow_step_t), c_voidp, index_t]
    flow_step_attach_rpa.restype = None

    flow_step_refill = _libs["divERGe"].get("diverge_flow_step_refill")
    flow_step_refill.argtypes = [POINTER(flow_step_t), c_double, c_void_p]
    flow_step_refill.restype = None
    flow_step_refill_Hself = _libs["divERGe"].get("diverge_flow_step_refill_Hself")
    flow_step_refill_Hself.argtypes = [POINTER(flow_step_t), c_double, c_void_p]
    flow_step_refill_Hself.restype = c_double

    flow_step_get_filling_Hself = _libs["divERGe"].get("diverge_flow_step_get_filling_Hself")
    flow_step_get_filling_Hself.argtypes = [POINTER(flow_step_t), c_void_p]
    flow_step_get_filling_Hself.restype = c_double

    # this function is here in order to have the flow_step_t defined...
    hartree_fock_get_flow_step = _libs["divERGe"].get("diverge_hartree_fock_get_flow_step", "cdecl")
    hartree_fock_get_flow_step.argtypes = [c_voidp]
    hartree_fock_get_flow_step.restype = POINTER(flow_step_t)

    # Euler integrator
    class struct_euler_t(Structure):
        pass
    euler_t = struct_euler_t
    struct_euler_t.__slots__ = [
        'Lambda',
        'dLambda',
        'Lambda_min',
        'dLambda_min',
        'dLambda_fac',
        'dLambda_fac_scale',
        'maxvert',
        'maxvert_hard_limit',
        'niter',
        'maxiter',
        'consider_maxvert_iter_start',
        'consider_maxvert_lambda'
    ]
    struct_euler_t._fields_ = [
        ('Lambda', c_double),
        ('dLambda', c_double),
        ('Lambda_min', c_double),
        ('dLambda_min', c_double),
        ('dLambda_fac', c_double),
        ('dLambda_fac_scale', c_double),
        ('maxvert', c_double),
        ('maxvert_hard_limit', c_double),
        ('niter', index_t),
        ('maxiter', index_t),
        ('consider_maxvert_iter_start', index_t),
        ('consider_maxvert_lambda', c_double)
    ]

    euler_defaults_CPP = _libs["divERGe"].get("diverge_euler_defaults_CPP", "cdecl")
    euler_defaults_CPP.argtypes = []
    euler_defaults_CPP.restype = euler_t

    euler_next = _libs["divERGe"].get("diverge_euler_next", "cdecl")
    euler_next.argtypes = [POINTER(euler_t), c_double]
    euler_next.restype = c_bool

    euler_nsteps_anticip = _libs["divERGe"].get("diverge_euler_nsteps_anticip", "cdecl")
    euler_nsteps_anticip.argtypes = [euler_t]
    euler_nsteps_anticip.restype = index_t

    # post processing
    class struct_postprocess_conf_t(Structure):
        pass
    struct_postprocess_conf_t.__slots__ = [
        'patch_q_matrices',
        'patch_q_matrices_use_dV',
        'patch_q_matrices_nv',
        'patch_q_matrices_max_rel',
        'patch_q_matrices_eigen_which',
        'patch_V',
        'patch_dV',
        'patch_Lp',
        'patch_Lm',
        'grid_lingap_vertex_file_P',
        'grid_lingap_vertex_file_C',
        'grid_lingap_vertex_file_D',
        'grid_lingap_vertex_loop_file_P',
        'grid_lingap_vertex_loop_file_C',
        'grid_lingap_vertex_loop_file_D',
        'grid_n_singular_values',
        'grid_use_loop',
        'grid_vertex_file',
        'grid_vertex_chan',
        'tu_which_solver_mode',
        'tu_skip_channel_calc',
        'tu_storing_threshold',
        'tu_storing_relative',
        'tu_n_singular_values',
        'tu_lingap',
        'tu_susceptibilities_full',
        'tu_susceptibilities_ff',
        'tu_selfenergy',
        'tu_channels',
        'tu_symmetry_maps',
        'tu_n_decomp_values',
        'tu_lingap_atscale',
        'tu_lingap_solver_mode',
        'tu_susceptibilities_bare',
        'tu_channel_calc_project',
        'tu_which_solver_mode_hermiticity_limit',
        'tu_rpa_chans',
        'tu_rpa_include_chi_pp',
        'tu_rpa_include_V_pp',
        'tu_rpa_nev',
        'tu_rpa_ncv',
        'tu_rpa_maxiter',
        'tu_rpa_tol',
        'tu_rpa_sorting',
        'tu_selfenergy_rs_dist',
        'tu_selfenergy_rs_mval',
    ]
    struct_postprocess_conf_t._fields_ = [
        ('patch_q_matrices', c_bool),
        ('patch_q_matrices_use_dV', c_bool),
        ('patch_q_matrices_nv', c_int),
        ('patch_q_matrices_max_rel', c_double),
        ('patch_q_matrices_eigen_which', c_char),
        ('patch_V', c_bool),
        ('patch_dV', c_bool),
        ('patch_Lp', c_bool),
        ('patch_Lm', c_bool),
        ('grid_lingap_vertex_file_P', c_char * int(1024)),
        ('grid_lingap_vertex_file_C', c_char * int(1024)),
        ('grid_lingap_vertex_file_D', c_char * int(1024)),
        ('grid_lingap_vertex_loop_file_P', c_char * int(1024)),
        ('grid_lingap_vertex_loop_file_C', c_char * int(1024)),
        ('grid_lingap_vertex_loop_file_D', c_char * int(1024)),
        ('grid_n_singular_values', c_int),
        ('grid_use_loop', c_bool),
        ('grid_vertex_file', c_char * int(1024)),
        ('grid_vertex_chan', c_char),
        ('tu_which_solver_mode', c_char),
        ('tu_skip_channel_calc', c_bool),
        ('tu_storing_threshold', c_double),
        ('tu_storing_relative', c_bool),
        ('tu_n_singular_values', index_t),
        ('tu_lingap', c_bool),
        ('tu_susceptibilities_full', c_bool),
        ('tu_susceptibilities_ff', c_bool),
        ('tu_selfenergy', c_int),
        ('tu_channels', c_int),
        ('tu_symmetry_maps', c_bool),
        ('tu_n_decomp_values', index_t),
        ('tu_lingap_atscale', c_bool),
        ('tu_lingap_solver_mode', c_char * int(4)),
        ('tu_susceptibilities_bare', c_int),
        ('tu_channel_calc_project', c_int),
        ('tu_which_solver_mode_hermiticity_limit', c_double),
        ('tu_rpa_chans', c_char * int(6)),
        ('tu_rpa_include_chi_pp', c_char),
        ('tu_rpa_include_V_pp', c_char),
        ('tu_rpa_nev', c_int),
        ('tu_rpa_ncv', c_int),
        ('tu_rpa_maxiter', c_int),
        ('tu_rpa_tol', c_double),
        ('tu_rpa_sorting', c_char),
        ('tu_selfenergy_rs_dist', c_float),
        ('tu_selfenergy_rs_mval', c_float),
    ]
    postprocess_conf_t = struct_postprocess_conf_t

    postprocess_conf_defaults_CPP = _libs["divERGe"].get("diverge_postprocess_conf_defaults_CPP", "cdecl")
    postprocess_conf_defaults_CPP.argtypes = []
    postprocess_conf_defaults_CPP.restype = postprocess_conf_t

    postprocess_conf_tu_storing_threshold_qrelative = _libs["divERGe"].get(
            "diverge_postprocess_conf_tu_storing_threshold_qrelative", "cdecl")
    postprocess_conf_tu_storing_threshold_qrelative.argtypes = [c_double]
    postprocess_conf_tu_storing_threshold_qrelative.restype = c_double

    postprocess_and_write = _libs["divERGe"].get("diverge_postprocess_and_write", "cdecl")
    postprocess_and_write.argtypes = [POINTER(flow_step_t), String]
    postprocess_and_write.restype = None

    postprocess_and_write_finegrained = _libs["divERGe"].get("diverge_postprocess_and_write_finegrained", "cdecl")
    postprocess_and_write_finegrained.argtypes = [POINTER(flow_step_t), String, POINTER(postprocess_conf_t)]
    postprocess_and_write_finegrained.restype = None

    postprocess_and_write_fg = _libs["divERGe"].get("diverge_postprocess_and_write_fg", "cdecl")
    postprocess_and_write_fg.argtypes = [POINTER(flow_step_t), String, POINTER(postprocess_conf_t)]
    postprocess_and_write_fg.restype = None

    def postprocess_and_write_PY( step, filename, **kwargs ):
        r"""
        wraps :c:func:`diverge_postprocess_and_write_finegrained` in a
        convenient pythonic way.

        :param step: :c:type:`diverge_flow_step_t` pointer
        :param filename: string where to save the postprocessing results
        :param \*\*kwargs: each member of :c:struct:`diverge_postprocess_conf_t`
            can be passed as kwarg (key1 = val1, key2 = val2, …). The defaults
            are those returned by :c:func:`diverge_postprocess_conf_defaults_CPP`.
        """
        cfg = postprocess_conf_defaults_CPP()
        for s in struct_postprocess_conf_t.__slots__:
            try:
                v = kwargs.pop(s)
                cfg.__setattr__( s, v )
            except KeyError:
                pass
        for k in kwargs.keys():
            mpi_py_eprint( "postprocess_and_write_PY: unused kwarg '%s'" % k )
        return postprocess_and_write_finegrained( step, filename, byref(cfg) )

    # Model output
    model_output_set_npath = _libs["divERGe"].get("diverge_model_output_set_npath", "cdecl")
    model_output_set_npath.argtypes = [c_int]
    model_output_set_npath.restype = None

    model_to_file = _libs["divERGe"].get("diverge_model_to_file", "cdecl")
    model_to_file.argtypes = [POINTER(model_t), String]
    if sizeof(c_int) == sizeof(c_void_p):
        model_to_file.restype = ReturnString
    else:
        model_to_file.restype = String
        model_to_file.errcheck = ReturnString

    # config
    class struct_model_output_conf_t(Structure):
        pass
    struct_model_output_conf_t.__slots__ = [
        'kc', 'kf', 'kc_ibz_path', 'kf_ibz_path', 'H', 'U', 'E', 'npath', 'fatbands', 'vert', 'hop',
        'apply_sgnsqrt',
    ]
    struct_model_output_conf_t._fields_ = [
        ('kc', c_int),
        ('kf', c_int),
        ('kc_ibz_path', c_int),
        ('kf_ibz_path', c_int),
        ('H', c_int),
        ('U', c_int),
        ('E', c_int),
        ('npath', c_int),
        ('fatbands', c_int),
        ('vert', c_int),
        ('hop', c_int),
        ('apply_sgnsqrt', c_int),
    ]
    model_output_conf_t = struct_model_output_conf_t

    model_output_conf_defaults_CPP = _libs["divERGe"].get("diverge_model_output_conf_defaults_CPP", "cdecl")
    model_output_conf_defaults_CPP.argtypes = []
    model_output_conf_defaults_CPP.restype = model_output_conf_t

    model_to_file_finegrained = _libs["divERGe"].get("diverge_model_to_file_finegrained", "cdecl")
    model_to_file_finegrained.argtypes = [POINTER(model_t), String, POINTER(model_output_conf_t)]
    if sizeof(c_int) == sizeof(c_void_p):
        model_to_file_finegrained.restype = ReturnString
    else:
        model_to_file_finegrained.restype = String
        model_to_file_finegrained.errcheck = ReturnString

    model_to_file_fg = _libs["divERGe"].get("diverge_model_to_file_fg", "cdecl")
    model_to_file_fg.argtypes = [POINTER(model_t), String, POINTER(model_output_conf_t)]
    if sizeof(c_int) == sizeof(c_void_p):
        model_to_file_fg.restype = ReturnString
    else:
        model_to_file_fg.restype = String
        model_to_file_fg.errcheck = ReturnString

    def model_to_file_PY( model, filename, **kwargs ):
        r"""
        function that wraps :c:func:`diverge_model_to_file_finegrained` in a
        pythonic way.

        :param model: diverge model
        :param filename: output file name
        :param \*\*kwargs: keyword arguments, where each member of
            :c:struct:`diverge_model_output_conf_t` can be passed as kwarg in
            the form ``key=val``. Defaults are those returned by
            :c:func:`diverge_model_output_conf_defaults_CPP`.
        """
        cfg = model_output_conf_defaults_CPP()
        for s in struct_model_output_conf_t.__slots__:
            try:
                v = kwargs.pop(s)
                cfg.__setattr__( s, v )
            except KeyError:
                pass
        for k in kwargs.keys():
            mpi_py_eprint( "model_to_file_PY: unused kwarg '%s'" % k )
        return model_to_file_finegrained( model, filename, byref(cfg) )

    # Momentum generator
    model_generate_meshes = _libs["divERGe"].get("diverge_model_generate_meshes", "cdecl")
    model_generate_meshes.argtypes = [POINTER(c_double), POINTER(c_double), index_t * int(3), index_t * int(3), (c_double * int(3)) * int(3)]
    model_generate_meshes.restype = lattice_t

    model_generate_mom_basis = _libs["divERGe"].get("diverge_model_generate_mom_basis", "cdecl")
    model_generate_mom_basis.argtypes = [c_void_p, c_void_p]
    model_generate_mom_basis.restype = None

    # Patching
    patching_find_fs_pts_C_ = _libs["divERGe"].get("diverge_patching_find_fs_pts_C", "cdecl")
    patching_find_fs_pts_C_.argtypes = [POINTER(model_t), POINTER(c_double), index_t, index_t, index_t, POINTER(POINTER(index_t)), POINTER(index_t)]
    patching_find_fs_pts_C_.restype = None
    def patching_find_fs_pts_PY( model, energies, nbands, np_ibz, np_ibz_search ):
        r"""
        returns a numpy array of :c:type:`index_t` with the indices of the found
        patches. wraps :c:func:`diverge_patching_find_fs_pts_C` in a pythonic way.

        :param model: :c:struct:`diverge_model_t` pointer
        :param energies: either None or pointer to a double (64bit) floating point array
            that holds energies for nbands bands on the mesh defined in the
            model, i.e. an (nk, nb) array
        :param nbands: number of bands to use. if energies is None, must coincide with the
            number of bands defined in the model
        :param np_ibz: number of patches that should be found in the IBZ
        :param np_ibz_search: number of points that are considered for the patch search
        """
        if energies is None:
            e_ptr = None
        else:
            e_ptr = energies.ctypes.data
        pts = (POINTER(index_t))()
        npts = index_t()
        patching_find_fs_pts_C_( model, e_ptr, nbands, np_ibz,
                    np_ibz_search, ctypes.byref(pts), ctypes.byref(npts) )
        pts_ary = view_array( pts, dtype=index_t, shape=(np.array(npts),) )
        pts_cpy = np.copy( pts_ary )
        mem_free( pts )
        return pts_cpy

    patching_free = _libs["divERGe"].get("diverge_patching_free", "cdecl")
    patching_free.argtypes = [POINTER(mom_patching_t)]
    patching_free.restype = None

    patching_from_indices = _libs["divERGe"].get("diverge_patching_from_indices", "cdecl")
    patching_from_indices.argtypes = [POINTER(model_t), c_voidp, index_t]
    patching_from_indices.restype = POINTER(mom_patching_t)

    patching_autofine = _libs["divERGe"].get("diverge_patching_autofine", "cdecl")
    patching_autofine.argtypes = [POINTER(model_t), POINTER(mom_patching_t), POINTER(c_double), index_t, index_t, c_double, c_double, c_double]
    patching_autofine.restype = None

    patching_symmetrize_refinement = _libs["divERGe"].get("diverge_patching_symmetrize_refinement", "cdecl")
    patching_symmetrize_refinement.argtypes = [POINTER(model_t), POINTER(mom_patching_t)]
    patching_symmetrize_refinement.restype = None

    # Symmetrize
    generate_symm_maps = _libs["divERGe"].get("diverge_generate_symm_maps", "cdecl")
    generate_symm_maps.argtypes = [POINTER(model_t)]
    generate_symm_maps.restype = None

    generate_symm_maps_set_precision = _libs["divERGe"].get("diverge_generate_symm_maps_set_precision", "cdecl")
    generate_symm_maps_set_precision.argtypes = [c_double, c_double, c_double, c_double, c_double, c_double]
    generate_symm_maps_set_precision.restype = None

    generate_symm_maps_set_precision_global = _libs["divERGe"].get("diverge_generate_symm_maps_set_precision_global", "cdecl")
    generate_symm_maps_set_precision_global.argtypes = [c_double]
    generate_symm_maps_set_precision_global.restype = None

    # get/set new interface
    class generate_symm_maps_precision_t(Structure):
        pass
    generate_symm_maps_precision_t.__slots__ = [
        'ASSERT_POSITION_BEYOND',
        'ORBITAL_OVERLAP',
        'POS_EQUAL',
        'MIN_ORBITAL_WEIGHT',
        'BOND_EQUAL',
        'MATRIX_ZERO',
    ]
    generate_symm_maps_precision_t._fields_ = [
        ('ASSERT_POSITION_BEYOND', c_double),
        ('ORBITAL_OVERLAP', c_double),
        ('POS_EQUAL', c_double),
        ('MIN_ORBITAL_WEIGHT', c_double),
        ('BOND_EQUAL', c_double),
        ('MATRIX_ZERO', c_double),
    ]
    generate_symm_maps_precision_set = _libs["divERGe"].get("diverge_generate_symm_maps_precision_set", "cdecl")
    generate_symm_maps_precision_set.argtypes = [generate_symm_maps_precision_t]
    generate_symm_maps_precision_set.restype = None
    generate_symm_maps_precision_get = _libs["divERGe"].get("diverge_generate_symm_maps_precision_get", "cdecl")
    generate_symm_maps_precision_get.argtypes = []
    generate_symm_maps_precision_get.restype = generate_symm_maps_precision_t

    symmetrize_2pt_coarse = _libs["divERGe"].get("diverge_symmetrize_2pt_coarse", "cdecl")
    symmetrize_2pt_coarse.argtypes = [POINTER(model_t), POINTER(complex128_t), POINTER(complex128_t)]
    symmetrize_2pt_coarse.restype = c_double

    symmetrize_2pt_fine = _libs["divERGe"].get("diverge_symmetrize_2pt_fine", "cdecl")
    symmetrize_2pt_fine.argtypes = [POINTER(model_t), POINTER(complex128_t), POINTER(complex128_t)]
    symmetrize_2pt_fine.restype = c_double

    symmetrize_mom_coarse = _libs["divERGe"].get("diverge_symmetrize_mom_coarse", "cdecl")
    symmetrize_mom_coarse.argtypes = [POINTER(model_t), POINTER(c_double), index_t, POINTER(c_double)]
    symmetrize_mom_coarse.restype = c_double

    symmetrize_mom_fine = _libs["divERGe"].get("diverge_symmetrize_mom_fine", "cdecl")
    symmetrize_mom_fine.argtypes = [POINTER(model_t), POINTER(c_double), index_t, POINTER(c_double)]
    symmetrize_mom_fine.restype = c_double

    symmetrize_hoppings = _libs["divERGe"].get("diverge_symmetrize_hoppings", "cdecl")
    symmetrize_hoppings.argtypes = [POINTER(model_t), c_voidp, c_voidp, c_double]
    symmetrize_hoppings.restype = c_voidp

    # Additional symmetry related stuff
    merge_rs_orb = _libs["divERGe"].get("diverge_merge_rs_orb", "cdecl")
    merge_rs_orb.argtypes = [POINTER(model_t)]
    merge_rs_orb.restype = None

    # Testing
    run_tests_ = _libs["divERGe"].get("diverge_run_tests", "cdecl")
    run_tests_.argtypes = [c_int, POINTER(POINTER(c_char))]
    run_tests_.restype = c_int
    def run_tests( args=[] ):
        r"""
        run all unit tests shipped with divERGe to check health, wraps
        :c:func:`diverge_run_tests` without pointer stuff for the argc/argv
        parameters.

        *Note*: You must initialize the library before calling this function!

        :param args: list of strings to pass as an argument to CATCH (the testing
               framework). To enable a specific test filter, set
               args=['[filter]']. For example, the BHK tests can be run with
               args=['[BHK]'].
        """
        try:
            arr = (c_char_p * (len(args) + 1))()
            arr[1:] = [ a.encode('utf8') for a in args ]
            arr[0] = b"diverge.py"
            return run_tests_( len(arr), POINTER(POINTER(c_char))(arr) )
        except:
            mpi_py_eprint("could not find test function")
            return 1

    # hacking
    model_hack = _libs["divERGe"].get("diverge_model_hack", "cdecl")
    model_hack.argtypes = [POINTER(model_t), String, String]
    model_hack.restype = None
    model_print_hacks = _libs["divERGe"].get("diverge_model_print_hacks", "cdecl")
    model_print_hacks.argtypes = None
    model_print_hacks.restype = None

    hack = _libs["divERGe"].get("diverge_hack", "cdecl")
    hack.argtypes = [c_voidp, String, String]
    hack.restype = None
    print_hacks = _libs["divERGe"].get("diverge_print_hacks", "cdecl")
    print_hacks.argtypes = None
    print_hacks.restype = None

    # shared memory...
    shared_malloc = _libs['divERGe'].get('shared_malloc', 'cdecl')
    shared_malloc.argtypes = [c_int64]
    shared_malloc.restype = c_voidp
    shared_calloc = _libs['divERGe'].get('shared_calloc', 'cdecl')
    shared_calloc.argtypes = [c_int64, c_int64]
    shared_calloc.restype = c_voidp
    shared_free = _libs['divERGe'].get('shared_free', 'cdecl')
    shared_free.argtypes = [c_voidp]
    shared_free.restype = None
    shared_exclusive_enter = _libs['divERGe'].get('shared_exclusive_enter', 'cdecl')
    shared_exclusive_enter.argtypes = [c_voidp]
    shared_exclusive_enter.restype = c_int
    shared_exclusive_wait = _libs['divERGe'].get('shared_exclusive_wait', 'cdecl')
    shared_exclusive_wait.argtypes = [c_voidp]
    shared_exclusive_wait.restype = None
    shared_malloc_rank = _libs['divERGe'].get('shared_malloc_rank', 'cdecl')
    shared_malloc_rank.argtypes = []
    shared_malloc_rank.restype = c_int
    shared_malloc_size = _libs['divERGe'].get('shared_malloc_size', 'cdecl')
    shared_malloc_size.argtypes = []
    shared_malloc_size.restype = c_int
    shared_malloc_barrier = _libs['divERGe'].get('shared_malloc_barrier', 'cdecl')
    shared_malloc_barrier.argtypes = []
    shared_malloc_barrier.restype = None

    # qnan
    qnan_gen = _libs["divERGe"].get("diverge_qnan_gen", "cdecl")
    qnan_gen.argtypes = [ c_uint64 ]
    qnan_gen.restype = c_double
    qnan_get = _libs["divERGe"].get("diverge_qnan_get", "cdecl")
    qnan_get.argtypes = [ c_double ]
    qnan_get.restype = c_uint64
    qnan_isnan = _libs["divERGe"].get("diverge_qnan_isnan", "cdecl")
    qnan_isnan.argtypes = [ c_double ]
    qnan_isnan.restype = c_int
    fnan_gen = _libs["divERGe"].get("diverge_fnan_gen", "cdecl")
    fnan_gen.argtypes = [ c_double ]
    fnan_gen.restype = c_double
    fnan_get = _libs["divERGe"].get("diverge_fnan_get", "cdecl")
    fnan_get.argtypes = [ c_double ]
    fnan_get.restype = c_double
    fnan_isnan = _libs["divERGe"].get("diverge_fnan_isnan", "cdecl")
    fnan_isnan.argtypes = [ c_double ]
    fnan_isnan.restype = c_int
    qnanf_gen = _libs["divERGe"].get("diverge_qnanf_gen", "cdecl")
    qnanf_gen.argtypes = [ c_uint32 ]
    qnanf_gen.restype = c_float
    qnanf_get = _libs["divERGe"].get("diverge_qnanf_get", "cdecl")
    qnanf_get.argtypes = [ c_float ]
    qnanf_get.restype = c_uint32
    qnanf_isnan = _libs["divERGe"].get("diverge_qnanf_isnan", "cdecl")
    qnanf_isnan.argtypes = [ c_float ]
    qnanf_isnan.restype = c_int
    fnanf_gen = _libs["divERGe"].get("diverge_fnanf_gen", "cdecl")
    fnanf_gen.argtypes = [ c_float ]
    fnanf_gen.restype = c_float
    fnanf_get = _libs["divERGe"].get("diverge_fnanf_get", "cdecl")
    fnanf_get.argtypes = [ c_float ]
    fnanf_get.restype = c_float
    fnanf_isnan = _libs["divERGe"].get("diverge_fnanf_isnan", "cdecl")
    fnanf_isnan.argtypes = [ c_float ]
    fnanf_isnan.restype = c_int

    class tu_formfactor_idx_t(Structure):
        pass
    tu_formfactor_idx_t.__slots__ = [ 't', 'd' ]
    tu_formfactor_idx_t._fields_ = [ ('t', index_t), ('d', c_double) ]

    tu_formfactor_map_free                = _libs["divERGe"].get("tu_formfactor_map_free"      , "cdecl")
    tu_formfactor_map_free.argtypes       = [c_voidp]
    tu_formfactor_map_free.restype        = None
    tu_formfactor_map_get                 = _libs["divERGe"].get("tu_formfactor_map_get"       , "cdecl")
    tu_formfactor_map_get.argtypes        = [c_voidp, index_t, index_t, index_t, index_t, index_t]
    tu_formfactor_map_get.restype         = tu_formfactor_idx_t
    tu_formfactor_map_get_tu              = _libs["divERGe"].get("tu_formfactor_map_get_tu"    , "cdecl")
    tu_formfactor_map_get_tu.argtypes     = [c_voidp, tu_formfactor_t]
    tu_formfactor_map_get_tu.restype      = tu_formfactor_idx_t
    tu_formfactor_map_get_tu_inv          = _libs["divERGe"].get("tu_formfactor_map_get_tu_inv", "cdecl")
    tu_formfactor_map_get_tu_inv.argtypes = [c_voidp, tu_formfactor_t]
    tu_formfactor_map_get_tu_inv.restype  = tu_formfactor_idx_t
    tu_formfactor_map_init                = _libs["divERGe"].get("tu_formfactor_map_init"      , "cdecl")
    tu_formfactor_map_init.argtypes       = [POINTER(model_t)]
    tu_formfactor_map_init.restype        = c_voidp
    tu_formfactor_periodicity             = _libs["divERGe"].get("tu_formfactor_periodicity"   , "cdecl")
    tu_formfactor_periodicity.argtypes    = [POINTER(model_t)]
    tu_formfactor_periodicity.restype     = c_voidp

    # redo the typedefs
    rs_hopping_t = struct_rs_hopping_t
    rs_vertex_t = struct_rs_vertex_t
    mom_patching_t = struct_mom_patching_t
    model_t = struct_model_t
    internals_t = struct_internals_t
    tu_formfactor_t = struct_tu_formfactor_t
    flow_step_t = struct_flow_step_t
    euler_t = struct_euler_t

    phonon_vertex_generator_t = CFUNCTYPE(UNCHECKED(None), POINTER(flow_step_t), c_double,
                                          POINTER(complex128_t), c_voidp)
    phonons_set_vertex_generator = _libs["divERGe"].get("diverge_phonons_set_vertex_generator", "cdecl")
    phonons_set_vertex_generator.argtypes = [POINTER(model_t), phonon_vertex_generator_t,
                                             POINTER(flow_step_t), c_voidp]
    phonons_set_vertex_generator.restype = None

    import numpy as np
    zeros = np.zeros

    def view_array( mem, dtype=np.complex128, shape=(1,) ):
        r"""
        give an array view on existing memory

        :param dtype: data type that the view is using
        :param shape: all dimensions (in C ordering) that the view is using
        """
        dtype = np.dtype(dtype)
        return np.ctypeslib.as_array( cast(mem, POINTER(c_char)), shape=(*shape,dtype.itemsize) ).view( dtype=dtype ).reshape( shape )

    def alloc_array( shape, dtype = "complex128_t" ):
        r"""
        allocate an array of given data type and shape such that it is not cleared by
        the python garbage collector

        :param shape: all dimensions (in C ordering)
        :param dtype: data type. can be ``"complex128_t"``, ``"rs_hopping_t"``,
            ``"rs_vertex_t"``, or ``"tu_formfactor_t"``. data type name must be
            passed *as python string*.
        """
        if dtype == "complex128_t":
            return view_array( mem_alloc_complex128_t(np.prod(shape)), dtype=np.complex128, shape=shape )
        elif dtype == "rs_hopping_t":
            return view_array( mem_alloc_rs_hopping_t(np.prod(shape)), dtype=struct_rs_hopping_t, shape=shape )
        elif dtype == "rs_vertex_t":
            return view_array( mem_alloc_rs_vertex_t(np.prod(shape)), dtype=struct_rs_vertex_t, shape=shape )
        elif dtype == "tu_formfactor_t":
            return view_array( mem_alloc_tu_formfactor_t(np.prod(shape)), dtype=struct_tu_formfactor_t, shape=shape )
        else:
            try:
                return view_array( mem_alloc(np.prod(shape) * dtype().itemsize), dtype=dtype, shape=shape )
            except:
                mpi_py_eprint("cannot allocate array of type '%s'" % dtype)
                return None

    print_ = print

    def print( *args, **kwargs ):
        """
        wraps the python print function to work with MPI
        """
        if mpi_comm_rank() == 0:
            print_( *args, **kwargs )

    def autoflow( hoppings=None, vertex=None, nk=None, nkf=None, lattice=np.eye(3),
                 no=1, SU2=1, nspin=1, sites=[[0,0,0]], model_output="model.dvg",
                 post_output="post.dvg", flow_output="flow.dat", rs_symmetries=None,
                 orb_symmetries=None, mode="tu", npatches_ibz=6,
                 formfactor_maxdist=2.01, channels="PCD", ibz_path=[], maxvert=50.0,
                 mu=None, nu=None ):
        r"""
        Function for the simplest possible FRG flow.

        Can be used to get familiar with the library, or to do some extremely
        rapid coding for a 'standard' FRG run. Outputs to three files by default
        and has some drastic simplifications built in, with no control left to
        the user. You are strongly advised to (a) build on top of this function
        or (b) use the actual API for actual (serious) projects.

        :param hoppings: :c:struct:`rs_hopping_t` array with the hopping
            elements. Created by ``diverge.zeros((n_hop,),
            dtype=diverge.rs_hopping_t)``. **required**.
        :param vertex: :c:struct:`rs_vertex_t` array with the interaction
            elements. Created by ``diverge.zeros((n_vert,),
            dtype=diverge.rs_vertex_t)``. **required**.
        :param nk: length 3 integer tuple for the momentum mesh. **required**.
        :param nkf: length 3 integer tuple for the refined momentum mesh,
            default: refinement factor 15
        :param lattice: (3,3) float64 array for the lattice vectors in C
            ordering, default: ``np.eye(3)``
        :param no: number of orbitals, default: 1
        :param SU2: use :math:`SU(2)` symmetry, default: 1
        :param nspin: number of spin degrees of freedom
            (:math:`n_\mathrm{spin}`), default: 1 (since SU(2) is active)
        :param sites: (n_orb, 3) float64 array for the positions in C ordering
            (see :c:member:`diverge_model_t.positions`), default: ``[[0,0,0]]``
        :param model_output: string for the model output file
            (see :c:func:`diverge_model_to_file`), default: ``"model.dvg"``
        :param post_output: string for the postprocessing output file
            (see :c:func:`diverge_postprocess_and_write`), default:
            ``"post.dvg"``
        :param flow_output: string for the flow output file (see :ref:`Flow`),
            default: ``"flow.dat"``
        :param rs_symmetries: (n_sym, 3, 3) array or None. use these matrices as
            real-space symmetries (see :ref:`Symmetries`), default: None
        :param orb_symmetries: (n_sym, n_orb, n_orb) array or None. use these
            matrices as orbital symmetries, default: None
        :param mode: string for backend selection, default: ``"tu"``
        :param npatches_ibz: in case ``mode == "patch"``, the number of patches
            to look for in the IBZ
            (see :c:func:`diverge_model_internals_patch`), default: 6
        :param formfactor_maxdist: in case ``mode == "tu"``, the formfactor
            cutoff distance (see :c:func:`diverge_model_internals_tu`), default
            2.01
        :param channels: string that holds the diagrammatic channels that should
            be included in the FRG flow (see :c:func:`diverge_flow_step_init`),
            default: ``"PCD"``
        :param ibz_path: array that holds the crystalc coordinates of the high
            symmetry path for band structures
            (see :c:member:`diverge_model_t.ibz_path`), default: []
        :param maxvert: value of maximum vertex element that is considered
            'diverged' (see :c:struct:`diverge_euler_t`).
        :param mu: chemical potential :math:`\mu`
            (see :c:func:`diverge_model_set_chempot`), default: None
        :param nu: filling value :math:`\nu` between zero and one
            (see :c:func:`diverge_model_set_filling`), default: None
        """

        errors = 0
        init(None, None)
        compilation_status()

        if (hoppings is None) or (vertex is None) or (nk is None):
            mpi_py_eprint("must provide hoppings, vertex, and nk")
            errors += 1

        if len(sites) != no:
            mpi_py_eprint("sites array must be of shape (%i, 3)" % no)
            errors += 1

        if (not (rs_symmetries is None)) and (not (orb_symmetries is None)):
            num_sym = len(rs_symmetries)
            if num_sym != len(orb_symmetries):
                mpi_py_eprint("number or orbital symmetries does not match number of realspace symmetries")
                errors += 1
            if rs_symmetries.shape != (num_sym, 3, 3):
                mpi_py_eprint("realspace symmetries must be of shape (%i, 3, 3)" % num_sym)
                errors += 1
            if orb_symmetries.shape != (num_sym, no, no):
                mpi_py_eprint("orbital symmetries must be of shape (%i, %i, %i)" % (num_sym, no, no))
                errors += 1

        if errors > 0:
            mpi_py_eprint("aborting due to previous errors")
            mpi_exit(errors)

        if SU2>0 and nspin != 1:
            nspin = 1
            mpi_py_eprint("for SU2>0, nspin=1 must be set; resetting")

        if nkf is None:
            nkf = np.copy(nk)
            default_fac = 1 if mode == "patch" else 15
            nkf[nkf != 0] = default_fac
            mpi_py_eprint("using refinement of factor %i as default" % default_fac)

        mean_hop = np.abs(np.array(hoppings['t']).view(np.complex128)).sum()
        mean_vert = np.abs(np.array(vertex['V']).view(np.complex128)).sum()
        if mean_hop < 0.5 or mean_hop > 50:
            mpi_py_eprint("consider readjusting your units, autoflow is optimized for hoppings of order one.")
        if mean_vert < 0.5 or mean_vert > 50:
            mpi_py_eprint("consider readjusting your units, autoflow is optimized for vertices of order one.")

        model = model_init()

        model.contents.name = b"autoflow"

        model.contents.nk[:] = nk
        model.contents.nkf[:] = nkf

        lattice_view = view_array( model.contents.lattice, dtype=np.float64, shape=(3,3) )
        lattice_view[:,:] = lattice

        model.contents.n_orb = no
        positions_view = view_array( model.contents.positions, dtype=np.float64, shape=(no,3) )
        positions_view[:,:] = sites

        model.contents.SU2 = SU2
        model.contents.n_spin = nspin

        hoppings_copy = alloc_array( hoppings.shape, "rs_hopping_t" )
        hoppings_copy[:] = hoppings
        model.contents.hop = hoppings_copy.ctypes.data
        model.contents.n_hop = hoppings_copy.size

        vertex_copy = alloc_array( vertex.shape, "rs_vertex_t" )
        vertex_copy[:] = vertex
        model.contents.vert = vertex_copy.ctypes.data
        model.contents.n_vert = vertex_copy.size

        if not orb_symmetries is None and not rs_symmetries is None:
            mpi_py_eprint( "setting symmetries" )
            orbsym_copy = alloc_array( orb_symmetries.shape, "complex128_t" )
            orbsym_copy[:] = orb_symmetries
            model.contents.orb_symmetries = orbsym_copy.ctypes.data
            rssym_view = view_array( model.contents.rs_symmetries, dtype=np.float64, shape=rs_symmetries.shape )
            rssym_view[:] = rs_symmetries
            model.contents.n_sym = orbsym_copy.shape[0]

        if len(ibz_path) > 0:
            model.contents.n_ibz_path = len(ibz_path)
            ibz_view = view_array( model.contents.ibz_path, dtype=np.float64, shape=(len(ibz_path), 3) )
            ibz_view[:] = ibz_path

        validate = model_validate( model )
        if validate:
            mpi_py_eprint("invalid model")
            mpi_exit( validate )

        model_internals_common( model )

        set_fill = False
        if not mu is None:
            model_set_chempot( model, None, -1, mu )
            set_fill = True
        if not nu is None:
            model_set_filling( model, None, -1, nu )
            set_fill = True
        if set_fill:
            mpi_py_eprint( "adjusted mu/nu. filling value: %.3f" % model_get_filling( model, None, -1 ) )

        if mode == "grid":
            model_internals_grid( model )
        elif mode == "patch":
            model_internals_patch( model, npatches_ibz )
        elif mode == "tu":
            model_internals_tu( model, formfactor_maxdist )
        checksum = model_to_file( model, model_output )
        mpi_py_eprint( "model output to %s, checksum %s" % (model_output, checksum) )

        step = flow_step_init( model, mode, channels )
        maxs = dict(vert=np.zeros(1), loop=np.zeros(2), chan=np.zeros(3))
        eu = euler_defaults_CPP()
        eu.dLambda_fac_scale = 1.0
        eu.dLambda_fac = 0.1
        eu.maxvert = maxvert

        mpi_py_eprint( "flow output to %s…" % flow_output )
        stdout_ = sys.stdout
        sys.stdout = mpi_stdout_logger( flow_output )

        print( "# %9s %12s %11s %11s %11s %11s %11s %11s" % ('Lambda', 'dLambda', 'Lp', 'Lm', 'dP', 'dC', 'dD', 'V') )
        while True:
            flow_step_euler( step, eu.Lambda, eu.dLambda )
            flow_step_vertmax( step, maxs['vert'].ctypes.data )
            flow_step_loopmax( step, maxs['loop'].ctypes.data )
            flow_step_chanmax( step, maxs['chan'].ctypes.data )
            print( "%.5e %.5e %.5e %.5e %.5e %.5e %.5e %.5e" %
                  (eu.Lambda, eu.dLambda, *maxs['loop'], *maxs['chan'], *maxs['vert']) )
            eu_next = euler_next( byref(eu), maxs['vert'][0] )
            if not eu_next:
                break
            sys.stdout.flush()

        sys.stdout = stdout_

        mpi_py_eprint( "postprocessing output to %s…" % post_output )
        postprocess_and_write( step, post_output )

        flow_step_free( step )
        model_free( model )
        finalize()

    class mpi_stdout_logger(object):
        r"""
        direct output to stdout and a file at the same time. usage:

        .. sourcecode:: python

            stdout_ = sys.stdout
            sys.stdout = mpi_stdout_logger(filename)
            # some code with print() statements
            sys.stdout = stdout_
        """
        def __init__(self, fname, mode="w"):
            if mpi_comm_rank() == 0:
                self.terminal = sys.stdout
                self.log = open(fname, mode)
        def write(self, message):
            if mpi_comm_rank() == 0:
                self.terminal.write(message)
                self.log.write(message)
        def flush(self):
            if mpi_comm_rank() == 0:
                self.terminal.flush()
                self.log.flush()

    def kidxc2f( k, nk, nkf ):
        kx = k // (nk[1]*nk[2])
        ky = (k % (nk[1]*nk[2])) // nk[2]
        kz = k % nk[2]
        kk = ( kx*nkf[0], ky*nkf[1], kz*nkf[2] )
        return (kk[0]*nk[1]*nkf[1] + kk[1])*nk[2]*nkf[2] + kk[2]

else: # _libs["divERGe"] is None
    print( info() )

