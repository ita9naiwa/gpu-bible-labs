"""Reference checks for Chapter 6. Run python3 -m pytest -q ch06 from the repository root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex06_swizzle_banks as e6  # noqa: E402


def test_ex06_bank_of():
    assert [e6.bank_of(a) for a in (0, 4, 128, 132)] == [0, 1, 0, 1]


def test_ex06_conflict_degrees():
    assert e6.conflict_degree(e6.column_read_addrs(32, 32, 4, 0)) == 32
    assert e6.conflict_degree([4 * c for c in range(32)]) == 1                    # row read
    assert e6.conflict_degree([0] * 32) == 1                                       # broadcast
    assert e6.conflict_degree(e6.column_read_addrs(32, 32, 4, 0, pad=1)) == 1


def test_ex06_padding():
    assert e6.padded_row_stride(32, 32) == 33
    assert 100 * 1 / 32 == 3.125
    assert (33 * 4) % 16 != 0           # the 16 B alignment that float4 and ldmatrix need is broken


def test_ex06_swizzle_hand_values():
    assert [e6.swizzle_offset(3, 3, 3, o) for o in (64, 192, 448)] == [72, 216, 504]
    assert e6.swizzle_offset(3, 3, 3, 0) == 0 and e6.swizzle_offset(3, 3, 3, 63) == 63     # row 0 stays the same
    assert all(e6.swizzle_offset(5, 0, 5, 32 * r + c) == 32 * r + (c ^ r) for r in range(32) for c in range(32))
    assert e6.swizzle_offset(3, 3, 3, 1 << 6 | 1 << 3) == (1 << 6)         # chunk 1 ^ row 1 = chunk 0


def test_ex06_swizzle_removes_conflicts():
    assert max(e6.swizzle_conflict_degree(5, 0, 5, 32, 32, 4, c, 4) for c in range(32)) == 1
    assert e6.conflict_degree(e6.column_read_addrs(32, 32, 4, 5)) == 32
    assert [e6.ldmatrix_phase_degree(0, 3, 3, 64, c) for c in range(8)] == [8] * 8
    assert [e6.ldmatrix_phase_degree(3, 3, 3, 64, c) for c in range(8)] == [1] * 8


def test_ex06_swizzle_properties():
    assert e6.swizzle_is_bijection(3, 3, 3, 512) and e6.is_involution(3, 3, 3, 512)
    assert e6.swizzle_is_bijection(5, 0, 5, 1024)
    assert e6.swizzle_is_bijection(2, 4, 3, 1 << 9)
    with pytest.raises(AssertionError):
        e6.swizzle_offset(3, 3, 2, 5)      # |S| >= B is violated (static_assert in swizzle.hpp)


def test_ex06_wrong_tile_width_bug():
    assert [e6.ldmatrix_phase_degree(3, 3, 3, 128, c) for c in range(8)] == [2] * 8
    assert [e6.ldmatrix_phase_degree(3, 3, 4, 128, c) for c in range(8)] == [1] * 8
