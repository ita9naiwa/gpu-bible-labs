# 06 · Shared memory bank conflicts

Can padding fix a scalar load and break a vector load?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch06/lab.py
python3 ch06/lab.py --pitch 132
python3 ch06/lab.py --pitch 144
python3 ch06/lab.py --xor
```

At a 128-byte pitch every vector starts in bank 0. XOR distributes the eight vectors in each phase across the banks. The total falls from 32 wavefronts to four. A pitch of 132 bytes also distributes scalar reads but breaks 16-byte alignment.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:vector-phases) · [Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html) · [Problems](problems.md) · [Extra practice](ex06_extra_practice.md) · [Worked solutions](solutions/ex06_extra_solutions.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `swizzle_conflict_degree`. The [test](test_core_ch06.py#L36) shows the inputs and expected results. Replace the function body in [`solutions/ex06_swizzle_banks.py`](solutions/ex06_swizzle_banks.py#L83) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch06/test_core_ch06.py::test_ex06_swizzle_removes_conflicts
python3 -m pytest -q ch06
```

## Continue

The [longer CPU experiment](../labs/ch06_swizzle_verifier.py) runs with `python3 labs/ch06_swizzle_verifier.py` after the setup above. For the [GPU implementation](../labs/ch06_tma_wavefronts_cute_b300.py), check the [hardware and build instructions](../labs/README.md) first.
