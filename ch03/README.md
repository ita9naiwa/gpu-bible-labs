# 03 · Memory coalescing

Why do two warp loads request ten sectors but touch only nine?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch03/lab.py
python3 ch03/lab.py --offset 1
python3 ch03/lab.py --offset 8
```

A one-float shift makes each warp touch five sectors. Sector 4 appears in both requests. Counting it twice gives ten requests for nine distinct sectors. An eight-float shift restores sector alignment.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:transactions) · [Chapter 3](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `sectors_touched`. The [test](test_core_ch03.py#L13) shows the inputs and expected results. Replace the function body in [`solutions/ex03_coalescing_reduction.py`](solutions/ex03_coalescing_reduction.py#L18) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch03/test_core_ch03.py::test_ex03_sector_counts
python3 -m pytest -q ch03
```

## Continue

For the [GPU implementation](../labs/ch03_cute_dsl_b300.py), check the [hardware and build instructions](../labs/README.md) first.
