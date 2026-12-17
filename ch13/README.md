# 13 · RMSNorm across warps

Can one warp normalize column 257?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch13/lab.py
python3 ch13/lab.py --layout contiguous
python3 ch13/lab.py --layout contiguous --other-column 2048
```

The two nonzero values contribute 9 and 16. The first layout leaves them in different warps, so a warp-local sum gives 64 instead of 38.4 for column 257. The contiguous layout hides the error until you move the other value to column 2,048.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:map) · [Chapter 13](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `b5_padding`. The [test](test_practice_ch13.py#L46) shows the inputs and expected results. Replace the function body in [`solutions/ex13_python_native_cuda.py`](solutions/ex13_python_native_cuda.py#L58) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch13/test_practice_ch13.py::test_ex13_b5_tile_width_and_padding
python3 -m pytest -q ch13
```

## Continue

The [longer CPU experiment](../labs/ch13_python_native_cuda.py) runs with `python3 labs/ch13_python_native_cuda.py` after the setup above. For the [GPU implementation](../labs/ch13_cute_twins_b300.py), check the [hardware and build instructions](../labs/README.md) first.
