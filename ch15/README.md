# 15 · MoE routing and expert padding

Where does token 3 go after expert padding?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch15/lab.py
python3 ch15/lab.py --tile 1
```

Token 3 has contributions in slots 2 and 10. Stopping after eight slots loses the second one. Check each slot for the padding marker. With a tile size of one, padding disappears and the bad stopping rule happens to work.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:histogram-scan) · [Chapter 15](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `moe_padding_bounds`. The [test](test_practice_ch15.py#L65) shows the inputs and expected results. Replace the function body in [`solutions/ex15_moe_nvfp4_grouped_gemm.py`](solutions/ex15_moe_nvfp4_grouped_gemm.py#L194) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch15/test_practice_ch15.py::test_ex15_moe_padding_bounds
python3 -m pytest -q ch15
```

## Continue

The [longer CPU experiment](../labs/ch15/ch15_moe_nvfp4_cpu.py) runs with `python3 labs/ch15/ch15_moe_nvfp4_cpu.py` after the setup above. For the [GPU implementation](../labs/ch15/exp2_router_permute_align_b300.py), check the [hardware and build instructions](../labs/README.md) first.
