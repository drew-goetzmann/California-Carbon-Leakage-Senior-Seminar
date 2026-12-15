"""The E4/E5 process pool falls back to serial work if a worker dies."""
import multiprocessing
import os

from leakage.experiments import pmap


def die_in_worker(x):
    """Kill the process when running in a pool worker; compute normally in the parent."""
    if multiprocessing.parent_process() is not None:
        os._exit(1)
    return x * x


def test_pmap_survives_a_dead_worker():
    state = {}
    cfg = {"outputs": {"workers": 2}}
    assert pmap(die_in_worker, [1, 2, 3], cfg, state) == [1, 4, 9]
    assert state.get("pool_broken") and "pool" not in state
    assert pmap(die_in_worker, [4, 5], cfg, state) == [16, 25]   # stays serial afterwards


def test_blas_is_single_threaded():
    import leakage  # noqa: F401  (sets the defaults before numpy loads)
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
