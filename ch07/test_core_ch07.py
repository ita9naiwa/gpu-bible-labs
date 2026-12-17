"""Reference checks for Chapter 7. Run python3 -m pytest -q ch07 from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex07_gemm_tiling as e7  # noqa: E402


def test_ex07_smem():
    assert e7.smem_bytes(128, 128, 32, 4) == 32768
    assert e7.smem_bytes(128, 256, 64, 2, stages=4) == 196608
    assert e7.smem_bytes(128, 256, 64, 2, stages=5) == 245760 > 227 * 1024   # over the 232,448 B opt-in limit
    assert e7.max_stages(128, 256, 64, 2) == 4


def test_ex07_tile_ai():
    assert [e7.tile_ai(n, n, 4) for n in (1, 32, 64, 128)] == [0.25, 8.0, 16.0, 32.0]
    assert e7.tile_ai(256, 256, 2) == 128.0
    ai = e7.ladder_ai()
    assert ai["naive"] == ai["coalesced"] == 0.25 and ai["tensor_core"] == 128.0
    assert ai["blocktile_1d"] > 9.375 > ai["smem_tiled"]         # 64 x 64 (16) is the first tile above the FP32 ridge (75 / 8 = 9.375)


def test_ex07_registers():
    assert e7.blocktile_config(128, 128, 8, 8) == dict(threads=256, acc_regs=64, min_regs=80)
    assert e7.blocktile_config(128, 128, 4, 4) == dict(threads=1024, acc_regs=16, min_regs=24)


def test_ex07_traffic():
    t = e7.gmem_traffic_bytes(4096, 4096, 4096, 128, 128, 4)
    n = e7.naive_traffic_bytes(4096, 4096, 4096, 4)
    assert t == 4_294_967_296 and n == 549_755_813_888 and n // t == 128


def test_ex07_waves():
    w = e7.num_waves(4096, 4096, 128, 128, 148)
    assert (w["tiles"], w["waves"]) == (1024, 7) and w["efficiency"] == pytest.approx(1024 / 1036)
    w2 = e7.num_waves(4096, 4096, 128, 256, 148)
    assert (w2["tiles"], w2["waves"]) == (512, 4) and w2["efficiency"] == pytest.approx(512 / 592)
    assert e7.num_waves(4096, 4096, 128, 128, 128)["efficiency"] == 1.0


@pytest.mark.parametrize("M,N,K", [(64, 64, 64), (70, 45, 70), (33, 129, 31)])
def test_ex07_tiled_gemm(M, N, K):
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    assert np.allclose(e7.tiled_gemm(A, B, 32, 32, 32), A @ B, atol=1e-4)


def test_ex07_buggy_gemm_fails_on_tail():
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((70, 70)), rng.standard_normal((70, 45))
    assert not np.allclose(e7.buggy_tiled_gemm(A, B, 32, 32, 32), A @ B)
    A2, B2 = rng.standard_normal((64, 64)), rng.standard_normal((64, 64))
    assert np.allclose(e7.buggy_tiled_gemm(A2, B2, 32, 32, 32), A2 @ B2)   # It is correct by chance when the sizes are multiples of the tile.


def test_ex07_time_bound():
    r = e7.gemm_time_lower_bound_us(4096, 4096, 4096, 2, 2250, 8)
    assert r["compute_us"] == pytest.approx(61.08, rel=1e-3) and r["memory_us"] == pytest.approx(12.58, rel=1e-3)
    assert r["limiter"] == "compute"
    m = e7.gemm_time_lower_bound_us(4096, 4096, 4096, 2, 1770.6, 6.7207)     # measured roof of chapter 1 (part b)
    assert m["compute_us"] == pytest.approx(77.62, rel=1e-4) and m["memory_us"] == pytest.approx(14.98, rel=1e-3)
    assert m["limiter"] == "compute" and m["ridge_flop_per_b"] == pytest.approx(263.45, abs=0.01)
    assert r["ridge_flop_per_b"] == pytest.approx(281.25)
