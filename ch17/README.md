# 17 · Compiler vectorization

Which thread owns element 9?

## Run the experiment

Run from the [repository root](../README.md) with Python 3.9 or later. [lab.py](lab.py) also runs as a single downloaded file.

```bash
python3 ch17/lab.py
python3 ch17/lab.py --div 1
python3 ch17/lab.py --div 1 --element 40
```

With eight consecutive BF16 values per thread, thread 1 owns element 9. The 16-byte group begins at element 8. With one element per thread per pass, thread 9 owns element 9 and returns for element 137. Its neighbors can still coalesce the first load.

[Work through the calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:tt-divisibility) · [Chapter 17](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html) · [Problems](problems.md)

## Check one problem

After [installing the test dependencies](../README.md#check-your-work), try implementing `p6_divisibility_vector_width`. The [test](test_practice_ch17.py#L60) shows the inputs and expected results. Replace the function body in [`solutions/practice_ch17.py`](solutions/practice_ch17.py#L93) in your own checkout. The first command checks that problem. The second checks the chapter.

```bash
python3 -m pytest -q ch17/test_practice_ch17.py::test_practice_ch17_p6_divisibility
python3 -m pytest -q ch17
```

## Continue

The [longer CPU experiment](../labs/ch17/ch17_inspect_all.py) runs with `python3 labs/ch17/ch17_inspect_all.py` after the setup above. For the [GPU implementation](../labs/ch17/exp4_llvm_addrspace_align_vectorize_b300.py), check the [hardware and build instructions](../labs/README.md) first.
