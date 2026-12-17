"""Reference checks for Chapter 2. Run python3 -m pytest -q ch02 from the repository root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex02_cute_layout as e2  # noqa: E402


def test_ex02_idx2crd():
    assert e2.idx2crd(11, (4, 3)) == (3, 2)
    assert e2.idx2crd(11, ((2, 2), 3)) == ((1, 1), 2)
    assert e2.idx2crd(5, (4, 3)) == (1, 1) and e2.buggy_idx2crd_rowmajor(5, (4, 3)) == (1, 2)


def test_ex02_layout_tables():
    assert e2.layout_table((4, 2), (2, 8)) == [0, 2, 4, 6, 8, 10, 12, 14]
    assert e2.layout_table((2, 3), (3, 1)) == [0, 3, 1, 4, 2, 5]
    assert e2.layout_table(((2, 2), 3), ((1, 6), 2)) == [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
    assert (e2.size((4, 2)), e2.cosize((4, 2), (2, 8))) == (8, 15)


def test_ex02_coalesce():
    cases = [(((2, (1, 6)), (1, (6, 2))), "12:1"), (((4, 2), (1, 4)), "8:1"), (((4, 2), (2, 8)), "8:2"),
             (((4, 2), (1, 8)), "(4,2):(1,8)")]
    for lay, want in cases:
        c = e2.coalesce(lay)
        assert e2.show(c) == want
        assert e2.same_function(lay, c)


def test_ex02_composition_matches_definition():
    A, B = ((6, 2), (8, 2)), ((4, 3), (3, 1))
    C = e2.composition(A, B)
    assert e2.show(C) == "((2,2),3):((24,2),8)"
    assert all(e2.layout_eval(*A, e2.layout_eval(*B, i)) == e2.layout_eval(*C, i) for i in range(12))
    A2 = ((4, 2), (1, 4))           # compact: A2(j) = j.  B = 4:2  ->  (A2∘B)(i) = A2(2i) = 0,2,4,6
    C2 = e2.composition(A2, (4, 2))
    assert e2.layout_table(*C2) == [e2.layout_eval(*A2, 2 * i) for i in range(4)]


def test_ex02_complement():
    cases = [(((4), (1)), 24, "6:4"), ((6, 4), 24, "4:1"), ((6, 4), 48, "(4,2):(1,24)"),
             (((2, 2), (1, 4)), 16, "(2,2):(2,8)")]
    for lay, m, want in cases:
        c = e2.complement(lay, m)
        assert e2.show(c) == want
        assert e2.is_bijection_onto(e2.make_layout(lay, c), m)


def test_ex02_divide_and_product():
    L, T = ((4, 2, 3), (2, 1, 8)), (4, 2)
    assert e2.show(e2.logical_divide(L, T)) == "((2,2),(2,3)):((4,1),(2,8))"
    assert e2.show(e2.logical_product((2, 1), (3, 1))) == "(2,3):(1,2)"
    assert e2.show(e2.logical_product(((2, 2), (1, 2)), (3, 1))) == "((2,2),3):((1,2),4)"
    # Splitting does not lose elements. It lists the same offset set in a different order.
    d = e2.logical_divide(L, T)
    assert sorted(e2.layout_table(*d)) == sorted(e2.layout_table(*L))


def test_ex02_random_composition_property():
    # The lhs is coalesced first (as in CuTe). A = (4,6):(1,4) becomes 24:1, so (A∘B)(i) = d·i holds without a rejection.
    A = ((4, 6), (1, 4))
    for d in (1, 2, 4):
        for s in (1, 2, 3, 4):
            C = e2.composition(A, (s, d))
            assert [e2.layout_eval(*C, i) for i in range(s)] == [d * i for i in range(s)]
    assert [e2.layout_eval(*e2.composition(A, (3, 2)), i) for i in range(3)] == [0, 2, 4]
    # For the lhs (4,6):(6,1), which is not coalesced, the first mode (4) is involved. If it does not divide evenly, the composition is rejected.
    A2 = ((4, 6), (6, 1))
    with pytest.raises(ValueError):
        e2.composition(A2, (3, 3))
