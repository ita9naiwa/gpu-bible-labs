# GPU kernels and longer CPU experiments

Run the commands below from the repository root. Start with the [chapter labs](../README.md) if you have a CPU. On a GPU, choose the command that matches your hardware and toolkit. The source for each experiment is in this directory, alongside the CPU models used to check it.

See the [recorded B300 results](https://github.com/ita9naiwa/modern-gpu-programming/tree/1091e89ff7df53831090b798577f9a939f739a99/labs#b300-measured-results) for the original hardware, software and timings.

## Run a kernel and profile it

On a B300 with CUDA Toolkit 13.4 and cuBLAS, build the Chapter 7 FP32 ladder with line information. The input size must be a multiple of 128.

```bash
nvcc -O3 -std=c++17 -lineinfo -arch=sm_103a labs/ch07_gemm_ladder.cu -o ch07 -lcublas
./ch07 2048
```

Compare each of the six kernels with cuBLAS. Look for `max|err|` and `ALL CHECKS PASSED` before comparing GFLOP/s. The first two kernels change which matrix elements neighboring threads read. The next four introduce shared memory, register tiles and vector loads. Try `./ch07 4096` to see how the gap to cuBLAS changes.

The Chapter 5 playbook prints its commands by default. Run the first line to inspect the profiler settings and the second to collect a report with Nsight Compute.

```bash
bash labs/ch05_ncu_profile_playbook.sh ncu-quick -- ./ch07 2048
bash labs/ch05_ncu_profile_playbook.sh ncu-quick --run -- ./ch07 2048
```

Run `bash labs/ch05_ncu_profile_playbook.sh help` to see the Nsight Systems, Compute Sanitizer and determinism commands. On another GPU, check the counter names with `ncu --query-metrics`. Profiled kernels may run at different clocks and undergo multiple replays. Use an ordinary run for timing.

### Build targets and dependencies

- For the Chapter 3 and 4 examples and the FP32 ladder, use `-arch=sm_90` on H100 or `-arch=sm_100a` on B200. Chapter 3 and the `cp.async` example require SM80 or newer. The bulk copy and barrier path in Chapter 4 needs SM90 or newer. Check the output for skipped cases.
- The Blackwell builds below use the architecture-specific flags from the B300 runs. Keep `-gencode arch=compute_103a,code=sm_103a` for the `tcgen05` examples that needed that spelling. Some upstream CUTLASS C++ tutorials rejected compute capability 10.3. The recorded runs of those tutorials used copies with only that device check changed. Hopper `wgmma` code built for `sm_90a` cannot run on B300.
- Set `CUTLASS` to a CUTLASS source checkout for commands that include its headers. The Chapter 9 CuTe Python wrapper can use `CUTLASS_DIR` pointing to [the recorded checkout](https://github.com/NVIDIA/cutlass/tree/fec108a57c92430cf2802ca970302ba12fe01e5d). For Python GPU labs, use an environment with the dependencies in the file header. The [B300 environment](#b300-python-environment) gives the versions for the later experiments.

### CUDA and Python companions

Build the C++ binaries in the repository root so the profiler commands below can find them. A successful check may print `PASS` or `ALL CHECKS PASSED`. If a script skips a backend, check its dependencies before comparing results. For Chapter 1, `bash labs/ch01_run_hw_constants_b300.sh` also builds a temporary binary and records clocks, PCIe, L2 and shared-memory behavior.

| Chapter | Build or run | Check |
|---|---|---|
| 01 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch01_latency_b300.cu -o ch01_latency_b300 && ./ch01_latency_b300` | `ALL CHECKS PASSED`. One `REGION` line per repeat (ns and cycles per dependent load) |
| 01 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch01_occupancy_b300.cu -o ch01_occupancy_b300 && ./ch01_occupancy_b300` | `ALL CHECKS PASSED`. Compare H1, H2 and H3 with the runtime API. |
| 01 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch01_b300_hw_constants_b300.cu -o ch01_hw_constants -lcuda && ./ch01_hw_constants` | L2, shared memory and PCIe rates |
| 01 | `python labs/ch01_cute_basics_b300.py` | Basic CuTe kernels |
| 02 | `nvcc -std=c++17 -arch=sm_103a --expt-relaxed-constexpr -I"$CUTLASS/include" labs/ch02_cute_layout_b300.cu -o ch02_cute_b300 && ./ch02_cute_b300` | CuTe and CPU layout agreement |
| 02 | `python labs/ch02_cute_layout_dsl_b300.py` | Layout checks in Python |
| 03 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch03_atomics_b300.cu -o ch03_atomics_b300 && ./ch03_atomics_b300` | `ALL CHECKS PASSED`. Both totals equal 2^26 |
| 03 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch03_cuda_core_patterns.cu -o ch03 && ./ch03` | Compare useful bandwidth at strides 1 and 32. |
| 03 | `python labs/ch03_cute_dsl_b300.py` | Copies, reductions and scans |
| 04 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch04_ptx_inline_fence.cu -o ch04 && ./ch04` | Check all copy paths. The source header shows how to inspect PTX and SASS. |
| 04 | `python labs/ch04_vec_add_cute_b300.py` | Vector addition |
| 05 | `nvcc -O3 -lineinfo -arch=sm_103a labs/ch05_aos_soa_b300.cu -o ch05_aos_soa && ./ch05_aos_soa` | Compare AoS and SoA time. |
| 05 | `nvcc -O3 -lineinfo -arch=sm_103a labs/ch05_determinism_b300.cu -o ch05_determinism && ./ch05_determinism` | Compare the number of distinct sums. |
| 05 | `nvcc -O1 -lineinfo -arch=sm_103a labs/ch05_sanitizer_cases_b300.cu -o ch05_sanitizer_cases && compute-sanitizer --tool memcheck ./ch05_sanitizer_cases scale_fixed` | Expect zero errors. See the header for the deliberately faulty cases. |
| 05 | `python labs/ch05_python_blocks_b300.py` | PyTorch and Triton checks |
| 05 | `python labs/ch05_cute_python_b300.py` | Profiling cases in CuTe Python |
| 06 | `nvcc -O3 -std=c++17 -arch=sm_103a --expt-relaxed-constexpr -I"$CUTLASS/include" labs/ch06_swizzle_b300.cu -o ch06_b300 && ./ch06_b300` | Check the transpose for every layout. |
| 06 | `python labs/ch06_swizzle_cute_b300.py` | Bank conflicts |
| 07 | `nvcc -O3 -std=c++17 -arch=sm_103a -Xptxas -v labs/ch07_tiles_bf16_b300.cu -o ch07_tiles_bf16_b300 && ./ch07_tiles_bf16_b300 4096` | `ALL CHECKS PASSED`. `-Xptxas -v` prints the register count of each tile |
| 07 | `nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -I"$CUTLASS/include" labs/ch07_tensor_core_ladder_b300.cu -o ch07_tc_ladder -lcublas -lcublasLt -lcuda && ./ch07_tc_ladder` | `ALL CHECKS PASSED`. BF16 Tensor Core ladder (`mma.sync` -> `tcgen05` -> `cuBLASLt`, `ch07_evidence/`) |
| 07 | `python labs/ch07_gemm_ladder_dsl_b300.py` | FP32 and BF16 GEMM in CuTe Python |
| 08 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch08_tma_mbarrier_b300.cu -o ch08_b300 -lcuda && ./ch08_b300 8192` | `ALL CHECKS PASSED` |
| 08 | `nvcc -O2 -std=c++17 -gencode arch=compute_103a,code=sm_103a labs/ch08_cluster_barrier_b300.cu -o ch08_cluster_barrier && ./ch08_cluster_barrier` | prints `PASS`, exit 0 |
| 08 | `python labs/ch08_tma_pipeline_cute_b300.py` | TMA pipeline |
| 09 | `python labs/ch09_quant_gemm_b300.py` | FP8 and NVFP4 quantization checks |
| 09 | `python labs/ch09_tcgen05_cute_dsl_b300.py` | `PASS` for a one-CTA GEMM |
| 09 | `nvcc -O2 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" labs/ch09_tcgen05_gemm_b300.cu -o ch09_tcgen05_gemm -lcuda && ./ch09_tcgen05_gemm` | `ALL CHECKS PASSED` for mode 0 |
| 09 | `python labs/ch09_lowprec_peak_sweep_b300.py` | Compare precision ceilings using PyTorch and CuTe DSL. |
| 09 | `nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -I"$CUTLASS/include" labs/ch09_tmem512_cluster_mcast_b300.cu -o ch09_tmem512_mcast -lcuda && ./ch09_tmem512_mcast` | 512-column TMEM limit, DSMEM and cluster multicast |
| 09 | `python labs/ch09_tmem_lifecycle_cute_b300.py` | Tensor memory allocation and release |
| 10 | `python labs/ch10_compile_timing_b300.py` | Compare compiled and eager RMSNorm. |
| 10 | `python labs/ch10_chapter_blocks_b300.py` | Triton and PyTorch chapter examples |
| 10 | `python labs/ch10_cute_fusion_b300.py` | CuTe forward and autograd checks |
| 11 | `python labs/ch11_flash_fwd_chapter_b300.py` | Triton forward pass |
| 11 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch11_sfu_exp2_b300.cu -o ch11_sfu_exp2 && ./ch11_sfu_exp2` | Compare `MUFU.EX2` with `MUFU.LG2` and polynomial emulation. |
| 11 | `python labs/ch11_fa4_fwd_bwd_b300.py` | FA4, cuDNN SDPA and Triton. Use `--dry-configs` to inspect shapes with dependencies installed. |
| 11 | `python labs/ch11_flash_fwd_cute_b300.py` | Attention forward pass |
| 12 | `python labs/ch12_advanced_patterns_b300.py` | Advanced CuTe patterns |
| 13 | `python labs/ch13_cute_twins_b300.py` | Compare implementations in CuTe Python |
| 14 | `python labs/ch14_inference_and_overlap_b300.py` | Graph replay and paged KV cache checks with FlashInfer and Triton |
| 14 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch14_sm_contention_b300.cu -o ch14_sm_contention -lcublas && ./ch14_sm_contention` | Compare copy engines and competing CTAs. |
| 14 | `python labs/ch14_sm_contention_cute_b300.py` | Persistent CTAs running alongside a GEMM |

### Chapter 14 on one node

Use one process per visible GPU for NCCL and NVSHMEM. Four ranks sharing one GPU cannot reproduce the four-device experiment. With one GPU, set `--nproc_per_node=1` for the first three commands. A one-rank sum checks the API but sends no data to a peer. The last example needs rank 3 to trigger the bad batch.

```bash
torchrun --standalone --nproc_per_node=4 labs/ch14_ddp_fsdp_b300.py ddp
torchrun --standalone --nproc_per_node=4 labs/ch14_ddp_fsdp_b300.py fsdp
torchrun --standalone --nproc_per_node=4 labs/ch14_symm_mem_and_graph_cute_b300.py
torchrun --standalone --nproc_per_node=4 labs/ch14_desync_b300.py fixed
```

Look for `PASS` on each training rank and compare the final weights with the single-GPU reference. Use `allreduce` in place of `ddp` to check that four ranks filled with 1, 2, 3 and 4 all get 10. In the fixed desynchronization test, all four ranks skip the same step and finish four gradient sums. The separate `bug` mode deliberately breaks collective order and can hang until a timeout.

For the C++ checks set `NCCL` and `NVSHMEM` to the installation directories containing `include/` and `lib/`. The following Bash commands match the single-node bootstrap settings in the [four-GPU log](https://github.com/ita9naiwa/modern-gpu-programming/blob/1091e89ff7df53831090b798577f9a939f739a99/labs/ch14_evidence/raw/four_gpu_check.log). Each program takes a rank, a rank count and a fresh shared filename. Rank 0 creates the file.

```bash
nvcc -O2 -arch=sm_103a -I"$NCCL/include" labs/ch14_nccl_allreduce_b300.cu \
  -o ch14_nccl_allreduce -L"$NCCL/lib" -l:libnccl.so.2
nvcc -O2 -rdc=true -arch=sm_103a -I"$NVSHMEM/include" labs/ch14_nvshmem_ring_b300.cu \
  -o ch14_nvshmem_ring -L"$NVSHMEM/lib" -l:libnvshmem_host.so.3 -lnvshmem_device -lcuda

export LD_LIBRARY_PATH="$NCCL/lib:$NVSHMEM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo
export NVSHMEM_BOOTSTRAP=UID NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo
run_ring_check() (
  set -e
  uid_dir=$(mktemp -d)
  pids=()
  for rank in 0 1 2 3; do
    "$1" "$rank" 4 "$uid_dir/uid" &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  exit "$status"
)
run_ring_check ./ch14_nccl_allreduce
run_ring_check ./ch14_nvshmem_ring
```

Expect zero maximum error on every rank. In the NVSHMEM ring, rank 0 receives from rank 3. In the NCCL graph the kernel adds one before the reduction, so the four initial values now sum to 14.

## B300 Python environment

For Chapters 15–17 the following `uv` commands install the Linux packages in the [Chapter 15 log](https://github.com/ita9naiwa/modern-gpu-programming/blob/1091e89ff7df53831090b798577f9a939f739a99/labs/ch15/logs/env_ch15.log). Use a separate environment from the CPU examples. Point `PYTHON` to the interpreter you want the experiment runners to use. Other chapters may need additional backends, including `flash-attn-4` for the Chapter 11 FA4 comparison.

```bash
uv venv --python 3.13 "$HOME/.local/envs/carbon-b300"
uv pip install -p "$HOME/.local/envs/carbon-b300/bin/python" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  torch==2.13.0 triton==3.7.1 numpy==2.4.6 ninja==1.13.2 \
  nvidia-cuda-nvcc==13.4.92 nvidia-cuda-crt==13.4.92 \
  nvidia-nvvm==13.4.92 nvidia-nvjitlink==13.4.92 \
  nvidia-cuda-cccl==13.3.4.3.1 nvidia-cuda-runtime==13.0.96 \
  nvidia-cublas==13.1.1.3 nvidia-cudnn-cu13==9.20.0.48 \
  nvidia-cuda-nvdisasm==13.5.37 nvidia-cuda-cuobjdump==13.5.37 \
  nvidia-cutlass-dsl==4.9.0 nvidia-cutlass-dsl-libs-cu13==4.9.0 \
  flashinfer-python==0.7.6.post1 \
  cuda-tile==1.7.0 nvidia-cuda-tileiras==13.4.92 \
  cuda-core==1.3.1 cuda-bindings==13.5.1
```

### Run one experiment in Chapters 15–17

The runners write to the chapter’s `logs/` directory, replacing earlier results with the same name. Use a separate checkout to keep the recorded logs intact. Each runner takes an experiment number from 1 to 5. Append `--with-ncu` for experiments that collect optional Nsight Compute counters.

```bash
export PYTHON="$HOME/.local/envs/carbon-b300/bin/python"
bash labs/ch15/run_ch15_exp.sh 1
bash labs/ch16/run_ch16_exp.sh 3
bash labs/ch17/run_ch17_exp.sh 3
```

- [Chapter 15](ch15/) starts with grouped NVFP4 GEMM. Compare the same routing distribution and matrix dimensions before comparing K tiles. Experiments 2–5 cover routing and padding, decode versus prefill, fused SwiGLU quantization and shared-expert overlap. [Repeated runs](https://github.com/ita9naiwa/modern-gpu-programming/tree/1091e89ff7df53831090b798577f9a939f739a99/labs/ch15/logs/runs/) are available for experiments 3 and 4.
- [Chapter 16](ch16/) experiment 3 changes the register allocation of a 640-thread block. Look for `EXP3_CUDA_SUCCESS`. Experiment 1 needs `CUTLASS_DIR` set to a full checkout including the dynamic persistent GEMM Python example. Experiments 2, 4 and 5 cover cross-block synchronization, a Transformer layer and L2 eviction hints.
- [Chapter 17](ch17/) experiment 3 follows an input through `mlir-opt`, `mlir-translate`, `opt`, `llc` and `ptxas` to a runnable kernel. Set `LLVM23_PREFIX` to the LLVM/MLIR installation containing `bin/` if needed. The [reference toolchain](https://github.com/ita9naiwa/modern-gpu-programming/blob/1091e89ff7df53831090b798577f9a939f739a99/labs/ch17/logs/env_ch17.log) used LLVM 23.1.7. Experiments 1, 2, 4 and 5 compare compiler output, layout conversions, address spaces and register spills. Check for `ALL CHECKS PASSED` in Chapters 15 and 17.
