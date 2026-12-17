# Modern GPU Programming Labs

Run the examples from [Modern GPU Programming](https://ita9naiwa.github.io/gpu-bible/) a chapter at a time. The first experiment in each chapter needs only Python 3.9 or later. It runs on a CPU with no downloads after checkout.

```bash
git clone https://github.com/ita9naiwa/gpu-bible-labs.git modern-gpu-programming-labs
cd modern-gpu-programming-labs
python3 ch02/lab.py
python3 ch02/lab.py --stride 1
```

Find thread 3 in both runs. Why does its third read move from slot 13 to slot 14? Work out the [starting offsets](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:complement), then try `--stride 3` and predict all four addresses.

## Choose a chapter

Each chapter has an executable `lab.py`, a problem set, Python solutions and tests. Run the commands from this directory. Use `python3 ch02/lab.py --help` to see the inputs for Chapter 2.

| Chapter | What to predict | Problems |
|---|---|---|
| [01 · Roofline and bandwidth](ch01/) | Can a vector add finish in 90 µs? | [Exercises](ch01/problems.md) |
| [02 · CuTe complement and TV layouts](ch02/) | Which four values does a thread load? | [Exercises](ch02/problems.md) |
| [03 · Memory coalescing](ch03/) | Why do two warp loads request ten sectors but touch only nine? | [Exercises](ch03/problems.md) |
| [04 · Asynchronous copy groups](ch04/) | Why can skipping an empty commit put tile 6 at risk? | [Exercises](ch04/problems.md) |
| [05 · FP32 atomic addition](ch05/) | Can every atomic update succeed and still give two sums? | [Exercises](ch05/problems.md) |
| [06 · Shared memory bank conflicts](ch06/) | Can padding fix a scalar load and break a vector load? | [Exercises](ch06/problems.md) |
| [07 · GEMM thread mapping](ch07/) | How many sectors does one warp request? | [Exercises](ch07/problems.md) |
| [08 · TMA barrier completion](ch08/) | Can a barrier release a reader too early? | [Exercises](ch08/problems.md) |
| [09 · Blackwell MMA accumulation](ch09/) | When does `ACCUMULATE` reset? | [Exercises](ch09/problems.md) |
| [10 · RMSNorm fusion and padding](ch10/) | Which zeros count in RMSNorm? | [Exercises](ch10/problems.md) |
| [11 · Online softmax](ch11/) | Can the answer change when we split four keys into smaller tiles? | [Exercises](ch11/problems.md) |
| [12 · CuTe swizzle addresses](ch12/) | Which shared memory word holds cell (5, 7) in the K7 transpose? | [Exercises](ch12/problems.md) |
| [13 · RMSNorm across warps](ch13/) | Can one warp normalize column 257? | [Exercises](ch13/problems.md) |
| [14 · Ring all-reduce](ch14/) | When does a ring all-reduce stop adding? | [Exercises](ch14/problems.md) |
| [15 · MoE routing and expert padding](ch15/) | Where does token 3 go after expert padding? | [Exercises](ch15/problems.md) |
| [16 · Stream-K scheduling](ch16/) | How much work does Stream-K give worker 11? | [Exercises](ch16/problems.md) |
| [17 · Compiler vectorization](ch17/) | Which thread owns element 9? | [Exercises](ch17/problems.md) |

## Check your work

The longer CPU examples and tests use NumPy and pytest. On Linux or macOS, set up Python 3.10 or later once from this directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest -q ch02/test_core_ch02.py::test_ex02_complement
python3 -m pytest -q ch02
python3 -m pytest -q
```

The repository includes working reference solutions. To check your own implementation, replace the relevant function in your local copy. Each chapter links a specific problem to its function and test.

## Run on a GPU

The opening labs calculate addresses, operation counts and numerical results on the CPU. To measure kernels, see the [CuTe Python, CUDA and Triton sources and build commands](labs/README.md). Some require a specific GPU architecture or multiple devices.

The labs and exercises are adapted from the [English manuscript at `1091e89`](https://github.com/ita9naiwa/modern-gpu-programming/tree/1091e89ff7df53831090b798577f9a939f739a99). The book keeps the original measurement logs. Third-party kernels retain their source notices.
