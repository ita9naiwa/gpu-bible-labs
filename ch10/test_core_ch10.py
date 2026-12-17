"""Reference checks for Chapter 10. Run python3 -m pytest -q ch10 from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex10_fusion_traffic as e10  # noqa: E402


def test_ex10_rmsnorm_bytes():
    m = d = 8192
    u, f = e10.chain_elems("rmsnorm", m, d)
    assert u == 8 * m * d + 2 * m + d and f == 4 * m * d + d
    ub, fb = e10.chain_bytes("rmsnorm", m, d)
    assert ub == 1073790976 and fb == 536887296


def test_ex10_speedups_and_time():
    s = {c: e10.predicted_speedup(c, 8192, 8192) for c in ("rmsnorm", "rope", "swiglu", "adaln")}
    assert s["rmsnorm"] == pytest.approx(2.0, abs=1e-3)
    assert s["rope"] == pytest.approx(2.75) and s["swiglu"] == pytest.approx(8 / 3)
    assert s["adaln"] == pytest.approx(2.5, abs=1e-3)
    assert e10.predicted_time_us(1073790976, 6.2217, eff=1.0) == pytest.approx(172.59, abs=0.01)   # measured copy rate, 1.0738e9 B / 6.2217e12 B/s
    assert e10.predicted_time_us(1073790976, 8.0) < e10.predicted_time_us(1073790976, 6.2217, eff=1.0)   # 167.78 us at 8 TB/s x 0.8


def test_ex10_gemm_is_compute_bound():
    kind, ai, ridge = e10.roofline_bound(2 * 8192 ** 3, 3 * 8192 ** 2 * 2, 2250e12, 8e12)
    assert kind == "compute" and ai == pytest.approx(2730.67, abs=0.01) and ridge == pytest.approx(281.25, abs=0.01)
    un, fu, frac = e10.epilogue_fusion_gain(8192, 8192, 8192)
    assert frac == pytest.approx(0.0811, abs=1e-4) and un > fu     # 43.15 / (488.67 + 43.15) = 0.08113 (B300 measured copy rate)
    assert e10.roofline_bound(8192, 3 * 8192 * 2, 2250e12, 8e12)[0] == "memory"  # elementwise
    kind_m, ai_m, ridge_m = e10.roofline_bound(2 * 8192 ** 3, 3 * 8192 ** 2 * 2, 1770.6e12, 6.2217e12)   # part (c), measured roof
    assert kind_m == "compute" and ai_m == pytest.approx(2730.67, abs=0.01) and ridge_m == pytest.approx(284.58, abs=0.01)


def test_ex10_launch_bound_decode():
    ub, fb = e10.chain_bytes("rmsnorm", 1, 4096)
    tu, tf = e10.chain_time_us(ub, 4), e10.chain_time_us(fb, 1)
    assert 20.0 < tu < 20.1 and 5.0 < tf < 5.1
    assert 3.9 < tu / tf < 4.0                       # The ratio is close to the kernel-count ratio (4×), not the byte ratio (2×).
    assert tu / tf > e10.predicted_speedup("rmsnorm", 1, 4096)


def test_ex10_row_does_not_fit():
    assert e10.row_fits_in_regs(16384) and not e10.row_fits_in_regs(32768)
    m, d = 8192, 32768
    assert e10.rmsnorm_fused_elems(m, d, True) == 4 * m * d + d
    assert e10.rmsnorm_fused_elems(m, d, False) == 5 * m * d + d
    u = e10.chain_elems("rmsnorm", m, d)[0]
    assert u / e10.rmsnorm_fused_elems(m, d, False) == pytest.approx(1.6, abs=1e-3)


def test_ex10_traffic_counter_matches_formula():
    rng = np.random.default_rng(0)
    M, D = 8, 16
    x, r = (rng.normal(size=(M, D)).astype(np.float32) for _ in range(2))
    w = rng.normal(size=D).astype(np.float32)
    y1, h1, b1 = e10.rmsnorm_residual_eager(x, r, w)
    y2, h2, b2 = e10.rmsnorm_residual_fused(x, r, w)
    assert np.allclose(y1, y2, atol=1e-5) and np.allclose(h1, h2)
    assert b1 == 4 * (8 * M * D + 2 * M + D) and b2 == 4 * (4 * M * D + D)
