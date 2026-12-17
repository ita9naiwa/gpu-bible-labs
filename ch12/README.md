# 12 · CuTe swizzle addresses

Which shared memory word holds cell (5, 7) in the K7 transpose?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch12/lab.py
python3 ch12/lab.py --shift 6
```

Row 5, column 7 starts at word 167. XOR with the row changes the column to 2, so the word becomes 162. Multiply by four to get byte 648. Shift by six bits instead of five and two rows now compete for each active bank.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:swizzle) · [Chapter 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html) · [Problems](problems.md) · [Extra practice](ex12_extra_practice.md) · [Worked solutions](solutions/ex12_extra_solutions.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `swizzle`. The [test](test_core_ch12.py#L20) shows the inputs and expected results. Replace the function body in [`solutions/ex12_cute_dsl_python.py`](solutions/ex12_cute_dsl_python.py#L73) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch12/test_core_ch12.py::test_ex12_swizzle_and_banks
python3 -m pytest -q ch12
```

## Continue

The [longer CPU experiment](../labs/ch12_cute_dsl_python.py) runs with `python3 labs/ch12_cute_dsl_python.py` after the setup above. For the [GPU implementation](../labs/ch12_cute_dsl_python.py), check the [hardware and build instructions](../labs/README.md) first.
