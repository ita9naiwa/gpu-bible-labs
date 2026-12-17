# 09 · Blackwell MMA accumulation

When does `ACCUMULATE` reset?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch09/lab.py
python3 ch09/lab.py --k 64
python3 ch09/lab.py --tile-k 128
```

At K = 128 the second tile contributes 53 to the previous sum of 17. Reset the accumulator there and you lose the 17. At K = 64 there is only one tile, so the bug stays hidden.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch09.html#ch08:tcgen05) · [Chapter 9](https://ita9naiwa.github.io/gpu-bible/chapters/ch09.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `tmem_alloc_columns`. The [test](test_core_ch09.py#L65) shows the inputs and expected results. Replace the function body in [`solutions/ex09_nvfp4_tmem.py`](solutions/ex09_nvfp4_tmem.py#L158) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch09/test_core_ch09.py::test_ex09_tmem_sizing
python3 -m pytest -q ch09
```

## Continue

The [longer CPU experiment](../labs/ch09_blackwell_nvfp4_tcgen05.py) runs with `python3 labs/ch09_blackwell_nvfp4_tcgen05.py` after the setup above. For the [GPU implementation](../labs/ch09_tmem_lifecycle_cute_b300.py), check the [hardware and build instructions](../labs/README.md) first.
