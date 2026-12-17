# 10 · RMSNorm fusion and padding

Which zeros count in RMSNorm?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch10/lab.py
python3 ch10/lab.py --width 8
python3 ch10/lab.py --last 5
```

The row has five values, including three real zeros. The three padding zeros have no weight in the mean. Using eight as the divisor changes the first output from 1.342 to 1.697. A row of width eight hides that mistake.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:triton) · [Chapter 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `chain_elems`. The [test](test_core_ch10.py#L13) shows the inputs and expected results. Replace the function body in [`solutions/ex10_fusion_traffic.py`](solutions/ex10_fusion_traffic.py#L21) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch10/test_core_ch10.py::test_ex10_rmsnorm_bytes
python3 -m pytest -q ch10
```

## Continue

The [longer CPU experiment](../labs/ch10_fused_rmsnorm_triton.py) runs with `python3 labs/ch10_fused_rmsnorm_triton.py` after the setup above. For the [GPU implementation](../labs/ch10_fused_rmsnorm_triton.py), check the [hardware and build instructions](../labs/README.md) first.
