# 02 · CuTe complement and TV layouts

Which four values does a thread load?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch02/lab.py
python3 ch02/lab.py --stride 1
python3 ch02/lab.py --pitch 5
```

With stride 2 the six starts are `0, 1, 8, 9, 16, 17`. Thread 3 adds offsets `0, 2, 4, 6` to its start, 9. Its third read is `9 + 4 = 13`. Changing the stride to 1 also changes the start, so the same read becomes `12 + 2 = 14`.

The second experiment uses a full warp. Try `--pitch 5`. Lane 1 now starts at byte 20. The first column spreads across 32 banks, but a 16-byte load there would be misaligned. Follow the [bank calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:tv-banks).

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:complement) · [Chapter 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html) · [Problems](problems.md) · [Extra practice](ex02_extra_practice.md) · [Worked solutions](solutions/ex02_extra_solutions.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `complement`. The [test](test_core_ch02.py#L44) shows the inputs and expected results. Replace the function body in [`solutions/ex02_cute_layout.py`](solutions/ex02_cute_layout.py#L175) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch02/test_core_ch02.py::test_ex02_complement
python3 -m pytest -q ch02
```

## Continue

The [longer CPU experiment](../labs/ch02_cute_layout_cpu.py) runs with `python3 labs/ch02_cute_layout_cpu.py` after the setup above. For the [GPU implementation](../labs/ch02_cute_layout_dsl_b300.py), check the [hardware and build instructions](../labs/README.md) first.
