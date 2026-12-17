# 16 · Stream-K scheduling

How much work does Stream-K give worker 11?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch16/lab.py
python3 ch16/lab.py --tiles 148
```

Whole tiles give the busiest worker 256 steps. Dividing the remaining work among 148 workers cuts the maximum to 139. Worker 11 contributes to two outputs, so these pieces need separate sums. At 148 tiles the last wave is full.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:stream-k) · [Chapter 16](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `schedule_wave_vs_streamk`. The [test](test_practice_ch16.py#L19) shows the inputs and expected results. Replace the function body in [`solutions/ex16_megakernels_persistent_scheduling.py`](solutions/ex16_megakernels_persistent_scheduling.py#L41) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch16/test_practice_ch16.py::test_ex16_wave_and_busy_sm_skew
python3 -m pytest -q ch16
```

## Continue

The [longer CPU experiment](../labs/ch16/ch16_scheduler_oracle_cpu.py) runs with `python3 labs/ch16/ch16_scheduler_oracle_cpu.py` after the setup above. For the [GPU implementation](../labs/ch16/exp1_triton_cute_clc_b300.py), check the [hardware and build instructions](../labs/README.md) first.
