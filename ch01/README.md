# 01 · Roofline and bandwidth

Can a vector add finish in 90 µs?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch01/lab.py
python3 ch01/lab.py --time-us 90
python3 ch01/lab.py --time-us 90 --cached-pct 20
```

At 90 µs the two FP32 reads and one write per addition would need 8.95 TB/s. If the cache supplies 20% of the reads, only 7.75 TB/s must cross the HBM interface. The 90 µs input is a hypothesis. The script calculates the bandwidth it would require.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:roofline) · [Chapter 1](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `arithmetic_intensity`. The [test](test_core_ch01.py#L12) shows the inputs and expected results. Replace the function body in [`solutions/ex01_roofline_occupancy.py`](solutions/ex01_roofline_occupancy.py#L17) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch01/test_core_ch01.py::test_ex01_arithmetic_intensity
python3 -m pytest -q ch01
```

## Continue

The [longer CPU experiment](../labs/ch01_roofline_bench.py) runs with `python3 labs/ch01_roofline_bench.py` after the setup above. For the [GPU implementation](../labs/ch01_cute_basics_b300.py), check the [hardware and build instructions](../labs/README.md) first.
