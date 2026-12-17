"""Reference checks for Chapter 1. Run python3 -m pytest -q ch01 from the repository root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex01_roofline_occupancy as e1  # noqa: E402


def test_ex01_arithmetic_intensity():
    assert e1.arithmetic_intensity(1, 12) == pytest.approx(1 / 12)
    assert e1.arithmetic_intensity(2, 12) == pytest.approx(1 / 6)


def test_ex01_ridge_and_classify():
    assert e1.ridge_point(75, 8) == pytest.approx(9.375)
    assert e1.ridge_point(2250, 8) == pytest.approx(281.25)
    assert e1.classify(8, 75, 8) == "memory-bound"
    assert e1.classify(8, 2250, 8) == "memory-bound"
    assert e1.classify(32, 75, 8) == "compute-bound"
    assert e1.classify(32, 2250, 8) == "memory-bound"


def test_ex01_attainable():
    t = e1.attainable_tflops(1 / 12, 75, 8)
    assert t == pytest.approx(0.6667, rel=1e-3)
    assert 100 * t / 75 == pytest.approx(0.889, rel=1e-3)
    assert e1.attainable_tflops(1000, 75, 8) == 75


def test_ex01_gemm_and_gemv():
    assert e1.gemm_ai(4096, 4096, 4096, 2) == pytest.approx(4096 / 3)
    assert e1.gemm_ai(1, 8192, 8192, 2) == pytest.approx(0.99977, rel=1e-4)
    assert e1.memory_time_us(134250496, 8) == pytest.approx(16.78, abs=0.01)


def test_ex01_occupancy_hand_values():
    o = e1.occupancy(256, 128, 48 * 1024)
    assert (o["blocks"], o["warps"], o["occupancy"], o["limiter"]) == (2, 16, 0.25, "registers")
    o = e1.occupancy(128, 64, 0)
    assert (o["blocks"], o["warps"], o["occupancy"]) == (8, 32, 0.5)
    assert e1.occupancy(1024, 32, 0)["occupancy"] == 1.0
    assert e1.occupancy(64, 16, 100 * 1024)["limiter"] == "smem"        # 228 KiB // 100 KiB = 2 blocks


def test_ex01_bug_is_missing_register_limit():
    assert e1.buggy_occupancy(256, 128, 48 * 1024) == 0.5      # the symptom of problem 7
    assert e1.occupancy(256, 128, 48 * 1024)["occupancy"] == 0.25
    # The bug does not show up in a setting where registers are not the bottleneck.
    assert e1.buggy_occupancy(256, 16, 0) == e1.occupancy(256, 16, 0)["occupancy"]


def test_ex01_little_law():
    lat_ns = e1.cycles_to_ns(600, 2.032)                    # 600 cycles @ 2.032 GHz = 295.28 ns
    assert lat_ns == pytest.approx(295.28, abs=0.01)
    assert e1.bytes_in_flight(lat_ns, 8) == pytest.approx(2_362_205, abs=1)
    assert e1.bytes_in_flight(lat_ns, 8) / 148 == pytest.approx(15_960.8, abs=0.1)
    warps = e1.warps_to_saturate(lat_ns, 8, 148, 512)
    assert warps == 32
    assert 100 * warps / 64 == 50.0


def test_ex01_roofline_table():
    rows = e1.roofline_table([("vec_add", 1, 12), ("gemm4096_fp16", 2 * 4096 ** 3, 3 * 4096 ** 2 * 2)], 2250, 8)
    assert [r[0] for r in rows] == ["vec_add", "gemm4096_fp16"]
    assert rows[0][2] == "memory-bound" and rows[1][2] == "compute-bound"
    assert rows[0][3] == pytest.approx(8 / 12) and rows[1][3] == 2250
