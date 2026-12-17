"""Reference checks for Chapter 5. Run python3 -m pytest -q ch05 from the repository root."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex05_ncu_triage as e5  # noqa: E402


def test_ex05_classify_bound():
    cases = [((12, 87), "memory-bound"), ((85, 30), "compute-bound"), ((18, 22), "latency-bound"),
             ((75, 80), "memory-bound"), ((50, 50), "balanced")]
    for args, want in cases:
        assert e5.classify_bound(*args) == want


def test_ex05_occupancy():
    assert e5.occupancy_limiter(256, 128, 48 * 1024) == (2, "registers", 0.25)
    blocks, lim, occ = e5.occupancy_limiter(256, 32, 100 * 1024)
    assert lim == "smem" and blocks == 2
    assert e5.occupancy_limiter(1024, 32, 0)[2] == 1.0


def test_ex05_stall_fix():
    st = {"long_scoreboard": 55, "barrier": 20, "short_scoreboard": 10, "not_selected": 12, "wait": 3}
    assert e5.top_stall_fix(st)[0] == "long_scoreboard"
    assert e5.top_stall_fix({"math_pipe_throttle": 62, "not_selected": 25, "wait": 13}) == (
        "math_pipe_throttle", "use_tensor_cores_or_lower_precision")
    assert e5.top_stall_fix({"not_selected": 90, "wait": 10})[0] == "wait"  # not_selected is not a bottleneck candidate


def test_ex05_coalescing_and_banks():
    assert [e5.sectors_per_request(s) for s in (1, 2, 4, 32)] == [4, 8, 16, 32]
    assert [e5.bank_conflict_ways(s) for s in (1, 2, 3, 4, 32)] == [1, 2, 1, 4, 32]
    assert e5.sectors_per_request(1, elem_bytes=8) == 8  # 8 B elements span 256 B


def test_ex05_triage_table():
    rows = {
        "A": (dict(sm_pct=8, dram_pct=91, duration_us=420, sectors_per_request=4.0, stalls={"long_scoreboard": 70}),
              ("memory-bound", "reduce_bytes_fuse_or_compress")),
        "B": (dict(sm_pct=35, dram_pct=30, duration_us=900, sectors_per_request=4.0, stalls={"long_scoreboard": 55, "wait": 5}),
              ("latency-bound", "prefetch_cp_async_or_improve_locality")),
        "C": (dict(sm_pct=12, dram_pct=18, duration_us=3.2, sectors_per_request=4.0, stalls={"wait": 50}),
              ("launch-bound", "fuse_kernels_or_cuda_graph")),
        "D": (dict(sm_pct=20, dram_pct=78, duration_us=600, sectors_per_request=16, stalls={"long_scoreboard": 60}),
              ("memory-bound", "fix_coalescing")),
        "E": (dict(sm_pct=88, dram_pct=25, duration_us=1500, sectors_per_request=4.0, stalls={"math_pipe_throttle": 62, "not_selected": 20}),
              ("compute-bound", "use_tensor_cores_or_lower_precision")),
    }
    for name, (t, want) in rows.items():
        assert e5.triage(t) == want, name


def test_ex05_determinism():
    assert e5.float_sum_distinct_results() > 1          # A change of order changes the bits.
    x = np.random.default_rng(3).normal(size=1001).astype(np.float32)
    assert e5.fixed_tree_sum(x) == e5.fixed_tree_sum(x.copy())
    assert e5.fixed_tree_sum(np.ones(1000)) == 1000.0
    src = "torch.backends.cudnn.benchmark = True\ny = x @ w\nout.index_add_(0, idx, vals)"
    assert e5.determinism_audit(src) == ["cudnn_benchmark", "missing_cublas_workspace_config",
                                          "missing_deterministic_flag", "scatter_add", "unseeded"]
    good = ("import os; os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'\ntorch.manual_seed(0)\n"
            "torch.use_deterministic_algorithms(True)\ny = x @ w")
    assert e5.determinism_audit(good) == []
    assert "float_atomicAdd" in e5.determinism_audit("__global__ void k(float* s){ atomicAdd(&s[0], 1.0f); }")
