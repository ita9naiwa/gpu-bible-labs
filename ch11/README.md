# 11 · Online softmax

Can the answer change when we split four keys into smaller tiles?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch11/lab.py
python3 ch11/lab.py --tile 4
```

When the maximum rises from 3 to 5, multiply the old numerator and denominator by `exp(3 - 5)`. The two-tile result agrees with a single tile at 0.498941. With one tile the faulty version never needs to rescale.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:by-hand-two-tiles) · [Chapter 11](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `hand_two_tile_output`. The [test](test_core_ch11.py#L33) shows the inputs and expected results. Replace the function body in [`solutions/ex11_online_softmax.py`](solutions/ex11_online_softmax.py#L84) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch11/test_core_ch11.py::test_ex11_hand_two_tile
python3 -m pytest -q ch11
```

## Continue

The [longer CPU experiment](../labs/ch11_flash_attention_triton.py) runs with `python3 labs/ch11_flash_attention_triton.py` after the setup above. For the [GPU implementation](../labs/ch11_flash_fwd_cute_b300.py), check the [hardware and build instructions](../labs/README.md) first.
