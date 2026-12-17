# 05 · FP32 atomic addition

Can every atomic update succeed and still give two sums?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch05/lab.py
python3 ch05/lab.py --ones 16
```

Add the two ones together before adding 16,777,216. Their sum reaches the next FP32 number. Add them one by one to the large value and each rounds away. Every update succeeds in both orders.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:determinism) · [Chapter 5](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `fixed_tree_sum`. The [test](test_core_ch05.py#L57) shows the inputs and expected results. Replace the function body in [`solutions/ex05_ncu_triage.py`](solutions/ex05_ncu_triage.py#L181) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch05/test_core_ch05.py::test_ex05_determinism
python3 -m pytest -q ch05
```

## Continue

For the [GPU implementation](../labs/ch05_cute_python_b300.py), check the [hardware and build instructions](../labs/README.md) first.
