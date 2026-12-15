"""Carbon-leakage dispatch LP for the Western grid (see docs/MATH.md)."""
import os

# One BLAS/OpenMP thread per process, set before numpy loads. The LP work gains nothing
# from BLAS threads, and on Windows each OpenBLAS thread commits memory up front: with
# cvxpy's solver stack a 16-core machine commits ~3 GB per process, which made the E4/E5
# process pool crash on a busy laptop. Set these variables yourself to override.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
