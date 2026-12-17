"""Reference checks for Chapter 9. Run python3 -m pytest -q ch09 from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex09_nvfp4_tmem as e9  # noqa: E402


def test_ex09_e2m1_grid_and_rounding():
    assert e9.e2m1_grid() == [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    got = [e9.quantize_e2m1(x) for x in (2.4, 2.5, 5.0, 7.3, 0.75)]
    assert got == [2.0, 2.0, 4.0, 6.0, 1.0]
    assert e9.quantize_e2m1(-0.2) == 0 and e9.quantize_e2m1(-5.0) == -4.0


def test_ex09_exact_midpoints_and_neighbors():
    grid = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    for i, (a, b) in enumerate(zip(grid, grid[1:])):
        mid = (a + b) / 2
        assert e9.quantize_e2m1(np.nextafter(mid, a)) == a
        assert e9.quantize_e2m1(mid) == (b if i % 2 else a)
        assert e9.quantize_e2m1(np.nextafter(mid, b)) == b
    assert np.signbit(e9.quantize_e2m1(-0.2))


def test_ex09_scale_boundaries():
    for amax in [6 * 2**-6, 1344]:
        x = np.linspace(-amax, amax, 16)
        np.testing.assert_array_equal(e9.quantize_nvfp4_tensor(2*x), 2*e9.quantize_nvfp4_tensor(x))
    for amax in [0.008, 2688]:
        x = np.full(16, amax)
        assert not np.array_equal(e9.quantize_nvfp4_tensor(2*x), 2*e9.quantize_nvfp4_tensor(x))


def test_ex09_mxfp4_scale_amax10():
    assert e9.mx_scale_exponent(10) == 1
    e, deq = e9.mxfp4_quantize_block([10.0, 1.0])
    assert e == 1 and deq[0] == 8.0            # 10/2 = 5 → 4 → 8, error 2
    assert e9.mx_scale_exponent(6) == 0      # floor(log2 6)=2 → 2−2
    assert e9.mx_scale_exponent(0.75) == -3  # floor(log2 0.75)=−1 → −1−2
    assert e9.mx_scale_exponent(0) == 0


def test_ex09_nvfp4_scale_and_error():
    assert e9.round_e4m3(10 / 6) == 1.625
    assert e9.nvfp4_block_scale(10) == 1.625
    s, deq = e9.nvfp4_quantize_block([10.0] + [0.0] * 15)
    assert s == 1.625 and deq[0] == 9.75       # 10/1.625=6.15 → 6 → 9.75
    block = [10, -3, 0.7, 4.4, 1.1, -8.2, 0.1, 2.9, 5.5, -6.1, 0.4, 7.7, -1.6, 3.3, 9.1, -0.9]
    r = e9.compare_mx_nvfp4(block)
    assert r["amax_err"][0] == pytest.approx(2.0) and r["amax_err"][1] == pytest.approx(0.25)
    assert e9.round_e4m3(1e-5) == 0.0 and e9.round_e4m3(500) == 448.0


def test_ex09_bits_per_element():
    assert e9.bits_per_element(8, 32) == 8.25
    assert e9.bits_per_element(4, 32) == 4.25
    assert e9.bits_per_element(4, 16) == 4.5


def test_ex09_tmem_sizing():
    assert e9.tmem_total_bytes() == 262144
    assert e9.tmem_alloc_columns(192) == 256 and e9.tmem_alloc_columns(1) == 32 and e9.tmem_alloc_columns(512) == 512
    assert e9.max_acc_stages(128) == 4 and e9.max_acc_stages(256) == 2 and e9.max_acc_stages(192) == 2
    with pytest.raises(ValueError):
        e9.tmem_alloc_columns(513)


def test_ex09_wgmma_vs_tcgen05():
    assert e9.accumulator_regs_per_thread_wgmma(64, 256) == 128
    f = e9.wgmma_vs_tcgen05_facts()
    assert f["wgmma"]["accumulator"] == "registers" and f["tcgen05"]["accumulator"] == "tmem"
    assert f["wgmma"]["max_m_per_instr"] == 64 and f["tcgen05"]["max_m_per_instr"] == 256
    assert f["tcgen05"]["issued_by"] == "single thread"


def test_ex09_tensor_quantization_properties():
    rng = np.random.default_rng(0)
    x = rng.normal(size=64) * 3
    q = e9.quantize_nvfp4_tensor(x)
    assert q.shape == x.shape
    for i in range(0, 64, 16):  # Every restored value lies on the scale × E2M1 grid.
        s, _ = e9.nvfp4_quantize_block(x[i:i + 16])
        grid = np.array(e9.e2m1_grid()) * s
        assert all(np.min(np.abs(grid - abs(v))) < 1e-9 for v in q[i:i + 16])
    assert np.all(e9.quantize_nvfp4_tensor(np.zeros(32)) == 0)
    assert np.allclose(e9.quantize_nvfp4_tensor(x * 2), q * 2)
