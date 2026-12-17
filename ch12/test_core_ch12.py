"""Reference checks for Chapter 12. Run python3 -m pytest -q ch12 from the repository root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex12_cute_dsl_python as e12  # noqa: E402


def test_ex12_layout_offsets():
    assert e12.idx2off(13, (4, 8), (8, 1)) == 11
    assert e12.idx2off(5, ((2, 2), 8), ((1, 16), 2)) == 3
    assert e12.compact_colex_stride((4, 8)) == (1, 4)
    assert e12.compact_colex_stride(((2, 2), 8)) == ((1, 2), 4)
    assert e12.idx2off(229, (32, 32), (32, 1)) == 167


def test_ex12_swizzle_and_banks():
    assert e12.swizzle(5, 0, 5, 167) == 162
    assert e12.column_read_ways(0, 0, 0) == 32
    assert e12.column_read_ways(5, 0, 5) == 1
    assert e12.column_read_ways(5, 0, 6) == 2


def test_ex12_local_tile_and_composition():
    tile, start, zipped = e12.local_tile_2d((32, 32), (32, 1), (16, 16), (1, 0))
    assert tile == ((16, 16), (32, 1)) and start == 512
    assert zipped == (((16, 16), (2, 2)), ((32, 1), (512, 16)))
    assert e12.compose_offsets((32, 32), (32, 1), (8, 4), (4, 1)) == e12.layout_offsets((8, 4), (128, 32))


def test_ex12_smem_budget():
    s = e12.stage_bytes(128, 128, 64)
    assert (s["a"], s["b"], s["ab"], s["expect_tx"]) == (16384, 16384, 32768, 32768)
    assert e12.auto_stages(32768, 16384) == 6
    assert e12.smem_total(128, 16384, 6, 32768) == 213120
    assert e12.ctas_per_sm_smem(213120) == 1
    # A smaller cap exposes the different K2 and K4 reserve policies.
    assert e12.persistent_stages(32768, 0, cap=230400) == 7
    assert e12.auto_stages(32768, 0, cap=230400) == 6
    assert e12.persistent_stages(32768, 0) == 7 and e12.smem_total(256, 0, 7, 32768) == 229632
    assert e12.smem_flop_per_byte(128, 128, 64, 32768) == 64


def test_ex12_tmem_alloc():
    assert [e12.tmem_alloc_columns(c) for c in (1, 32, 33, 128, 192, 256, 512)] == [32, 32, 64, 128, 256, 256, 512]
    with pytest.raises(ValueError):
        e12.tmem_alloc_columns(513)


def test_ex12_roofline():
    t = e12.kernel_table()
    assert t["K1"]["ai"] == pytest.approx(1 / 12)
    assert round(t["K1"]["bw"] / 1e9) == 5412 and e12.pct(t["K1"]["bw"], e12.BW_MEAS) == 80.5
    assert round(t["K1"]["t_min_mem"] * 1e6, 2) == 29.96
    assert round(t["K2a"]["ai"], 1) == 1365.3
    assert round(t["K2a"]["flops"] / 1e12, 1) == 1191.4 and e12.pct(t["K2a"]["flops"], e12.BF16_SPEC) == 53.0
    assert e12.pct(t["K2a"]["flops"], e12.BF16_MEAS) == 67.3
    assert round(t["K2b"]["flops"] / 1e12, 1) == 1458.2 and e12.pct(t["K2b"]["flops"], e12.BF16_MEAS) == 82.4
    assert round(t["K5b"]["ai"], 2) == 2621.44 and e12.pct(t["K5b"]["flops"], e12.NVFP4_SPEC) == 31.0
    assert t["K6"]["ai"] == 512 and round(t["K6"]["flops"] / 1e12, 1) == 127.5


def test_ex12_static_layout_model_and_overhead():
    static3 = e12.compile_static_add_one(3)
    assert static3([10, 11, 12, 13, 14]) == [11, 12, 13, 13, 14]       # The last two elements are not processed.
    assert e12.compile_dynamic_add_one()([10, 11, 12, 13, 14]) == [11, 12, 13, 14, 15]
    assert e12.dlpack_overhead_pct(3, 2, 37.20) == 16.1 and e12.dlpack_overhead_pct(3, 3, 37.20) == 24.2


def test_ex12_ncu_triage():
    assert e12.triage(e12.NCU_K2A) == "compute"
    assert e12.triage(e12.NCU_K4) == "l1tex"
    assert e12.triage(e12.NCU_K6) == "underfilled"
    assert e12.triage({**e12.NCU_K2A, "duration_us": 3.0}) == "launch"
