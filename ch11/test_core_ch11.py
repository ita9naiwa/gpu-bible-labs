"""Reference checks for Chapter 11. Run python3 -m pytest -q ch11 from the repository root."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex11_online_softmax as e11  # noqa: E402


def test_ex11_online_stats():
    st = e11.online_stats([2, 5, 3, 7, 1, 4], 3)
    e = math.exp
    assert st[0][0] == 5 and st[0][1] == pytest.approx(e(-3) + 1 + e(-2))
    assert st[1][0] == 7
    assert st[1][1] == pytest.approx((e(-3) + 1 + e(-2)) * e(-2) + 1 + e(-6) + e(-3))
    x = np.array([2, 5, 3, 7, 1, 4.0])
    assert st[-1][1] == pytest.approx(np.exp(x - x.max()).sum())


def test_ex11_streaming_matches_naive():
    rng = np.random.default_rng(0)
    Q, K, V = (rng.normal(size=(48, 16)) for _ in range(3))
    for causal in (False, True):
        ref = e11.naive_attention(Q, K, V, causal)
        for block in (1, 7, 16, 48, 100):
            assert np.abs(e11.streaming_attention(Q, K, V, block, causal) - ref).max() < 1e-9


def test_ex11_hand_two_tile():
    w = np.exp([0, 2, 4, 4.0])
    assert e11.hand_two_tile_output() == pytest.approx((w / w.sum()) @ np.array([1, 2, 3, 4.0]))
    assert e11.hand_two_tile_output() == pytest.approx(3.3844789, abs=1e-6)


def test_ex11_bug_variants():
    rng = np.random.default_rng(0)
    Q, K, V = (rng.normal(size=(64, 16)) for _ in range(3))
    ref = e11.naive_attention(Q, K, V)
    for bug in ("no_rescale_O", "no_rescale_l"):
        assert np.abs(e11.streaming_attention(Q, K, V, 8, bug=bug) - ref).max() > 1e-3
        # With one tile, the rescale bug does not show up.
        assert np.abs(e11.streaming_attention(Q, K, V, 64, bug=bug) - ref).max() < 1e-9
    big_q, big_k = Q * 30, K * 20
    assert np.isfinite(e11.streaming_attention(big_q, big_k, V, 8)).all()
    assert not np.isfinite(e11.streaming_attention(big_q, big_k, V, 8, bug="no_max")).all()


def test_ex11_causal_tiles():
    assert e11.causal_tiles(1024, 128, 128) == 36
    assert e11.causal_tiles(1024, 64, 32) == 272
    for t in (1, 2, 5, 8):
        assert e11.causal_tiles(t * 64, 64, 64) == t * (t + 1) // 2
    assert e11.causal_tiles(256, 64, 32) == 20


def test_ex11_backward_memory_and_flops():
    n, d, h = 16384, 128, 32
    assert e11.backward_saved_bytes(n, d, h, 1, flash=False) == 4 * h * n * d * 2 + h * n * n * 2 == 17716740096
    assert e11.backward_saved_bytes(n, d, h, 1, flash=True) == 536870912 + 32 * 16384 * 4
    assert e11.attention_flops(n, d, kind="bwd") / e11.attention_flops(n, d, kind="fwd") == 2.5
    assert e11.attention_flops(n, d, causal=True) == e11.attention_flops(n, d) / 2


def test_ex11_logsumexp_recompute():
    rng = np.random.default_rng(1)
    S = rng.normal(size=(5, 12)) * 4
    P = np.exp(S - S.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    assert np.abs(e11.recompute_P(S, e11.row_logsumexp(S)) - P).max() < 1e-12
