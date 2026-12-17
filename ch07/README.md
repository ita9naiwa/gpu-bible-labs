# 07 · GEMM thread mapping

How many sectors does one warp request?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch07/lab.py
python3 ch07/lab.py --pitch 4097
```

Track `C[17, 2]`. The coalesced assignment places it in warp 17, lane 2. With a pitch of 4,096 floats the warp reads B in four sectors. One extra float per row shifts the start of row 3 by 12 bytes, so the same 32 words touch five sectors.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:step1-2) · [Chapter 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `tile_ai`. The [test](test_core_ch07.py#L20) shows the inputs and expected results. Replace the function body in [`solutions/ex07_gemm_tiling.py`](solutions/ex07_gemm_tiling.py#L32) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch07/test_core_ch07.py::test_ex07_tile_ai
python3 -m pytest -q ch07
```

## Continue

For the [GPU implementation](../labs/ch07_gemm_ladder_dsl_b300.py), check the [hardware and build instructions](../labs/README.md) first.
