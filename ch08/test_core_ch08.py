"""Reference checks for Chapter 8. Run python3 -m pytest -q ch08 from the repository root."""
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex08_mbarrier_pipeline as e8  # noqa: E402


def test_ex08_stage_and_phase():
    assert e8.stage_and_phase(11, 4) == (3, 0)
    assert e8.stage_and_phase(13, 4) == (1, 1)
    assert e8.stage_and_phase(4, 4) == (0, 1)
    # The phase flips once per lap (every stages iterations).
    assert [e8.stage_and_phase(k, 3)[1] for k in range(12)] == [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]


def test_ex08_max_stages():
    assert 16384 + 32768 == 49152
    assert e8.max_stages(16384, 32768) == 4
    assert e8.max_stages(16384, 16384, reserve=0) == 7  # 232448 // 32768


def test_ex08_full_barrier_needs_pending_and_tx_zero():
    ev = [("arrive_expect_tx", 16384), ("complete_tx", 8192), ("complete_tx", 8192)]
    assert e8.simulate_full_barrier(1, ev) == [0, 0, 1]
    # If the TMA finishes first (tx is negative), the phase still does not flip before the arrival.
    assert e8.simulate_full_barrier(1, [("complete_tx", 100), ("arrive_expect_tx", 100)]) == [0, 1]
    # With count 2, two arrivals are needed.
    assert e8.simulate_full_barrier(2, [("arrive",), ("arrive",)]) == [0, 1]


def test_ex08_try_wait_parity_semantics():
    assert e8.wait_succeeds(0, 0) is False   # consumer: waits for the first phase to complete
    assert e8.wait_succeeds(0, 1) is True    # producer: the slot starts empty, so it passes at once
    assert e8.wait_succeeds(1, 0) is True    # after the first phase completes
    assert e8.wait_succeeds(1, 1) is False


def test_ex08_pipeline_bugs():
    ok = e8.simulate_pipeline(16, 4)
    assert ok["status"] == "ok" and ok["producer_k"] == ok["consumer_k"] == 16
    d1 = e8.simulate_pipeline(16, 4, producer_parity_fix=False)
    assert (d1["status"], d1["producer_k"], d1["consumer_k"]) == ("deadlock", 0, 0)
    d2 = e8.simulate_pipeline(16, 4, empty_count=2, consumer_arrivals=1)
    assert (d2["status"], d2["producer_k"], d2["consumer_k"]) == ("deadlock", 4, 4)
    r = e8.simulate_pipeline(16, 4, consumer_parity_fix=False)
    assert r["status"] == "race" and r["consumer_k"] == 0
    # It is correct when empty_count matches the number of arrivals.
    assert e8.simulate_pipeline(16, 4, empty_count=2, consumer_arrivals=2)["status"] == "ok"


def test_ex08_pipeline_time_and_min_stages():
    assert e8.pipeline_total_time(6, 2, 8, 2) == 32
    assert e8.pipeline_total_time(6, 8, 8, 2) == 20
    assert e8.min_stages_to_hide_latency(8, 2) == 5
    assert e8.pipeline_total_time(100, 5, 8, 2) == 8 + 100 * 2     # the latency is fully hidden
    assert e8.pipeline_total_time(100, 4, 8, 2) > 8 + 100 * 2      # one stage too few makes it slower
