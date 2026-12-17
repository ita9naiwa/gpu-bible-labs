# 14 · Ring all-reduce

When does a ring all-reduce stop adding?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch14/lab.py
python3 ch14/lab.py --ranks 8
```

With four ranks, a 2 GB buffer splits into four 500 MB chunks. Each rank sends three chunks during reduce-scatter and three during all-gather. With eight ranks the chunks shrink to 250 MB and each rank sends fourteen. Only the first phase adds values.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:collectives) · [Chapter 14](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `ring_allreduce_bytes`. The [test](test_practice_ch14.py#L28) shows the inputs and expected results. Replace the function body in [`solutions/ex14_parallelism_sizing.py`](solutions/ex14_parallelism_sizing.py#L43) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch14/test_practice_ch14.py::test_ex14_ring_allreduce
python3 -m pytest -q ch14
```

## Continue

The [longer CPU experiment](../labs/ch14_parallelism_estimator.py) runs with `python3 labs/ch14_parallelism_estimator.py` after the setup above. For the [GPU implementation](../labs/ch14_ddp_fsdp_b300.py), check the [hardware and build instructions](../labs/README.md) first.
