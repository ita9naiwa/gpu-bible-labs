# 04 · Asynchronous copy groups

Why can skipping an empty commit put tile 6 at risk?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch04/lab.py
python3 ch04/lab.py --skip-empty
python3 ch04/lab.py --wait 3
```

With empty commits the oldest real copy still advances toward the wait threshold while the pipeline drains. Remove those commits and tile 6 can still be in flight. Increasing the wait argument to 3 weakens the guarantee even for tile 0.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p04) · [Chapter 4](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `find_races`. The [test](test_core_ch04.py#L45) shows the inputs and expected results. Replace the function body in [`solutions/ex04_ptx_proxy.py`](solutions/ex04_ptx_proxy.py#L116) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch04/test_core_ch04.py::test_ex04_missing_fence_is_reported
python3 -m pytest -q ch04
```

## Continue

For the [GPU implementation](../labs/ch04_vec_add_cute_b300.py), check the [hardware and build instructions](../labs/README.md) first.
