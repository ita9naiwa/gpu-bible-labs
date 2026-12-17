"""Reference checks for Chapter 4. Run python3 -m pytest -q ch04 from the repository root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex04_ptx_proxy as e4  # noqa: E402


def test_ex04_state_space():
    ins = ["ld.global.nc.v4.f32 {a,b,c,d}, [%rd1]", "st.shared.u32 [%r2], %r3", "ld.param.u64 %rd4, [p0]",
           "ld.f32 %f1, [%rd5]", "ld.local.f32 %f2, [%rd6]", "ld.const.f32 %f3, [c0]",
           "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd2], 4096, [%r3]",
           "mov.u32 %r1, %tid.x"]
    assert [e4.state_space(i) for i in ins] == ["global", "shared", "param", "generic", "local", "const", "shared", "register"]


def test_ex04_bytes_and_sass():
    assert e4.bytes_per_thread("ld.global.nc.v4.f32") == 16
    assert 32 * e4.bytes_per_thread("ld.global.nc.v4.f32") == 512
    assert e4.bytes_per_thread("st.shared.b16") == 2
    assert e4.bytes_per_thread("ld.global.u64") == 8
    assert e4.sass_mem_op("LDG.E.128") == ("global", "load", 16)
    assert e4.sass_mem_op("LDS.U8") == ("shared", "load", 1)
    assert e4.sass_mem_op("LDGSTS.E.BYPASS.128") == ("global->shared", "async copy", 16)


@pytest.mark.parametrize("seq,racy", [
    ([e4.A_ST, e4.MBAR_TX, e4.G_LD], False),
    ([e4.G_ST, e4.SYNC, e4.A_LD], True),
    ([e4.G_ST, e4.FENCE_PA, e4.SYNC, e4.A_LD], False),
    ([e4.A_LD, e4.SYNC, e4.G_ST], True),
    ([e4.A_LD, e4.WAIT_READ, e4.SYNC, e4.G_ST], False),
    ([e4.G_ST, e4.G_LD], True),
    ([e4.G_ST, e4.SYNC, e4.FENCE_PA, e4.A_LD], True),   # The fence comes after SYNC, so there is no way to tell the issuing thread.
    ([e4.G_ST, e4.SYNC, e4.G_LD], False),
    ([e4.G_LD, e4.A_LD], False),   # A read after a read is not a conflict.
])
def test_ex04_find_races(seq, racy):
    assert bool(e4.find_races(seq)) is racy


def test_ex04_missing_fence_is_reported():
    assert e4.find_races([e4.G_ST, e4.SYNC, e4.A_LD]) == [(0, 2, [e4.FENCE_PA])]


def test_ex04_insert_missing_syncs():
    for consumer in (e4.G_LD, e4.G_ST, e4.A_LD):
        seq = [e4.A_ST, consumer]
        fixed = e4.insert_missing_syncs(seq)
        assert fixed == [e4.A_ST, e4.MBAR_TX, consumer]
        assert not e4.find_races(fixed)
        assert seq == [e4.A_ST, consumer]
    assert e4.insert_missing_syncs([e4.G_ST, e4.A_LD]) == [e4.G_ST, e4.FENCE_PA, e4.SYNC, e4.A_LD]
    # The fence must come before SYNC. A sequence with only SYNC gets the fence inserted before SYNC.
    assert e4.insert_missing_syncs([e4.G_ST, e4.SYNC, e4.A_LD]) == [e4.G_ST, e4.FENCE_PA, e4.SYNC, e4.A_LD]
    # If the fence comes after SYNC, the sequence is still racy. Fix it by adding one more SYNC after the fence.
    swapped = [e4.G_ST, e4.SYNC, e4.FENCE_PA, e4.A_LD]
    assert e4.find_races(swapped) == [(0, 3, [e4.SYNC])]
    assert e4.insert_missing_syncs(swapped) == [e4.G_ST, e4.SYNC, e4.FENCE_PA, e4.SYNC, e4.A_LD]
    assert e4.find_races(e4.insert_missing_syncs(swapped)) == []
    # WAIT_READ must also come before SYNC.
    assert e4.find_races([e4.A_LD, e4.SYNC, e4.WAIT_READ, e4.G_ST]) == [(0, 3, [e4.SYNC])]
    assert e4.insert_missing_syncs([e4.A_LD, e4.SYNC, e4.G_ST]) == [e4.A_LD, e4.WAIT_READ, e4.SYNC, e4.G_ST]
    fixed = e4.insert_missing_syncs(e4.BUGGY_EPILOGUE)
    assert e4.find_races(fixed) == []
    assert e4.find_races(e4.BUGGY_EPILOGUE) != []
    # A sequence that is already safe does not change.
    safe = [e4.A_ST, e4.MBAR_TX, e4.G_LD]
    assert e4.insert_missing_syncs(safe) == safe


def test_ex04_buggy_epilogue_pairs():
    assert e4.find_races(e4.BUGGY_EPILOGUE) == [(3, 5, ["FENCE_PA"]), (5, 6, ["SYNC", "WAIT_READ"]), (6, 8, ["FENCE_PA"])]


def test_ex04_expect_tx_and_parity():
    assert e4.expect_tx_bytes((128, 64), 2, num_tiles=2) == 32768
    assert e4.expect_tx_bytes((64, 64), 4) == 16384
    assert [e4.mbarrier_parity(n) for n in range(4)] == [0, 1, 0, 1]
    assert e4.REQUIRED[(e4.A_ST, e4.G_LD)] == {e4.MBAR_TX}
