"""Reference checks for Chapter 3. Run python3 -m pytest -q ch03 from the repository root."""
import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex03_coalescing_reduction as e3  # noqa: E402


def test_ex03_sector_counts():
    got = [(e3.sectors_touched(e3.warp_addresses(0, s)), e3.lines_touched(e3.warp_addresses(0, s))) for s in (1, 2, 32)]
    assert got == [(4, 1), (8, 2), (32, 32)]
    assert (e3.sectors_touched(e3.warp_addresses(16, 1)), e3.lines_touched(e3.warp_addresses(16, 1))) == (5, 2)


def test_ex03_efficiency():
    eff = [e3.efficiency(e3.warp_addresses(0, s)) for s in (1, 2, 32)]
    assert eff == pytest.approx([1.0, 0.5, 0.125])


def test_ex03_aos():
    a = e3.aos_field_addresses()
    assert e3.sectors_touched(a) == 12
    assert e3.efficiency(a) == pytest.approx(128 / 384)


def test_ex03_transpose():
    assert e3.transpose_sector_counts(1024) == (32, 4)


def test_ex03_shfl_down_trace():
    tr = e3.shfl_down_trace([1] * 32)
    assert len(tr) == 6
    assert [s[0] for s in tr] == [1, 2, 4, 8, 16, 32]
    vals = list(range(1, 33))
    assert e3.warp_reduce_sum(vals) == 528
    assert e3.shfl_xor_reduce(vals) == [528] * 32


def test_ex03_block_reduce_and_bug():
    assert e3.block_reduce(list(range(256))) == 32640
    assert e3.block_reduce([1.0] * 32) == 32
    vals = list(range(1, 33))
    assert e3.buggy_warp_result(vals) != 528
    assert e3.buggy_warp_result(vals) == 32 * 2 ** 5   # Lane 31 is out of range at every step, so it only doubles its own value. The result is not the sum.


def test_ex03_scan():
    assert e3.warp_inclusive_scan([1] * 32) == list(range(1, 33))
    v = [3, 1, 4, 1, 5, 9, 2, 6] * 4
    assert e3.warp_inclusive_scan(v) == list(itertools.accumulate(v))
    assert e3.warp_exclusive_scan([1] * 32) == list(range(32))
    assert e3.hillis_steele_adds(32) == 31 + 30 + 28 + 24 + 16 == 129


def test_ex03_reduction_time():
    assert e3.reduction_time_ms(2 ** 30, 8) == pytest.approx(0.5369, rel=1e-3)
