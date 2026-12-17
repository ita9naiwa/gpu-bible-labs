# 08 · TMA barrier completion

Can a barrier release a reader too early?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch08/lab.py
python3 ch08/lab.py --expect 8192
python3 ch08/lab.py --expect 32768
python3 ch08/lab.py --a-first
```

Each tile contributes 8,192 bytes. A barrier promised just 8,192 bytes can release the reader when A arrives, before B is ready. Promise 32,768 and it is still waiting for 16,384 after both copies finish.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:mbarrier) · [Chapter 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `simulate_full_barrier`. The [test](test_core_ch08.py#L25) shows the inputs and expected results. Replace the function body in [`solutions/ex08_mbarrier_pipeline.py`](solutions/ex08_mbarrier_pipeline.py#L47) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch08/test_core_ch08.py::test_ex08_full_barrier_needs_pending_and_tx_zero
python3 -m pytest -q ch08
```

## Continue

The [longer CPU experiment](../labs/ch08_mbarrier_pipeline_sim.py) runs with `python3 labs/ch08_mbarrier_pipeline_sim.py` after the setup above. For the [GPU implementation](../labs/ch08_tma_pipeline_cute_b300.py), check the [hardware and build instructions](../labs/README.md) first.
