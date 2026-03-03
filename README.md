# PyTorch Inference Profiling & Optimization Lab

**Profile → Diagnose → Optimize → Measure**

A systematic case study in GPU inference optimization, demonstrating how to use profiling tools to identify bottlenecks and apply targeted optimizations to a ResNet-50 model on an NVIDIA RTX 4090.

## Results

| Configuration | bs=1 Latency | Speedup | bs=32 Latency | Speedup | Throughput |
|---|---|---|---|---|---|
| Baseline (FP32, NCHW, eager) | 6.686 ms | 1.00x | 13.270 ms | 1.00x | 2,411 img/s |
| + channels_last (NHWC) | 6.744 ms | 0.99x | 12.949 ms | 1.02x | 2,472 img/s |
| + FP16 half precision | 7.559 ms | 0.88x | 7.409 ms | 1.79x | 4,319 img/s |
| + torch.compile | 0.951 ms | 7.03x | 9.437 ms | 1.41x | 3,391 img/s |
| **All combined** | **0.427 ms** | **15.65x** | **3.692 ms** | **3.59x** | **8,667 img/s** |

**15.65x latency reduction at batch size 1. 3.59x throughput improvement at batch size 32.**

## What's in this repo

```
profile_resnet50.py    # Step 1: Initial profiling to identify bottlenecks
optimize_resnet50.py   # Step 2: channels_last optimization with before/after comparison
optimize_full.py       # Step 3: Full optimization suite (channels_last + FP16 + torch.compile)
```

## The Profiling-Driven Approach

### Step 1: Profile to Find Bottlenecks

Using `torch.profiler`, we captured GPU kernel-level traces for a baseline ResNet-50 forward pass:

```
TOP CUDA KERNELS (Baseline):
  aten::cudnn_convolution    73.1%   682μs    (53 conv layers)
  cudnn_batch_norm           13.5%   125μs    (53 BN layers)
  nchwToNhwcKernel           12.1%   112μs    (layout conversions!)
  aten::relu_                 7.2%    67μs    (49 activations)
```

**Key finding:** 12% of GPU time wasted on `nchwToNhwcKernel` — memory layout conversions that cuDNN inserts because PyTorch defaults to NCHW but Tensor Cores operate in NHWC.

### Step 2: Apply Targeted Optimizations

**1. `channels_last` memory format** — Eliminates NCHW→NHWC layout conversion kernels
```python
model = model.to(memory_format=torch.channels_last)
x = x.to(memory_format=torch.channels_last)
```
Result: Removed conversion kernels, but batch norm kernel changed behavior. Marginal net improvement at small batch sizes — the RTX 4090 is memory bandwidth-rich enough that the conversion overhead is masked at bs=1.

**2. FP16 half precision** — Halves memory bandwidth requirements, enables FP16 Tensor Core paths
```python
model = model.half()
x = x.to(dtype=torch.float16)
```
Result: 1.79x speedup at bs=32. The memory bandwidth savings compound across 53 conv layers. Less impactful at bs=1 where kernel launch overhead dominates.

**3. `torch.compile` with `reduce-overhead` mode** — Compiles the model graph, fuses kernels, uses CUDA graphs to eliminate Python overhead
```python
model = torch.compile(model, mode="reduce-overhead")
```
Result: **7.03x speedup at bs=1.** This is the big one — eager mode has massive per-kernel launch overhead that dominates at small batch sizes. CUDA graphs batch all kernel launches into a single replay.

**4. All combined** — The optimizations compose multiplicatively
```python
model = model.half().to(memory_format=torch.channels_last)
model = torch.compile(model, mode="reduce-overhead")
```
Result: **15.65x at bs=1, 3.59x at bs=32.** The Triton-compiled kernels (visible in the profile as `triton_`) replace many separate CUDA kernels with fused versions.

### Step 3: Verify with Profiling

The final profile shows a fundamentally different kernel landscape:

```
OPTIMIZED KERNEL PROFILE:
  sm80_xmma_fprop_implicit_gemm (FP16 NHWC)   47.7%   205μs   (fused convolutions)
  triton_ (compiled/fused kernels)             18.8%    80μs   (BN + ReLU fused)
  cutlass_wmma_tensorop_f16                     9.2%    39μs   (WMMA Tensor Core path)
```

**Total CUDA time: 429μs (optimized) vs 928μs (baseline) = 2.16x raw kernel speedup**, with the remaining 15.65x coming from eliminated Python/launch overhead via CUDA graphs.

## Key Takeaways

1. **Profile first, optimize second.** The initial profile revealed that layout conversions (12%) were a bigger bottleneck than expected, while convolutions (73%) had less room for improvement at the kernel level.

2. **`torch.compile` is the single biggest optimization for inference latency**, especially at small batch sizes where Python overhead dominates GPU compute time.

3. **Optimizations compose non-linearly.** channels_last alone: ~1x. FP16 alone: 1.79x. torch.compile alone: 7x. All three together: **15.65x.** Each optimization unlocks better code paths for the others.

4. **The RTX 4090 is bandwidth-rich enough that some micro-optimizations (like layout format at bs=1) don't matter in isolation** — but they enable better kernel selection when combined with other optimizations.

## Hardware

- GPU: NVIDIA GeForce RTX 4090
- PyTorch: 2.5.1
- CUDA: 12.4
- cuDNN: 9.1.0

## How to Run

```bash
conda activate pytorch  # or your PyTorch environment
python profile_resnet50.py      # Initial profiling
python optimize_resnet50.py     # channels_last comparison
python optimize_full.py         # Full optimization suite
```

Chrome traces are exported as `.json` files — open them in `chrome://tracing` or [Perfetto](https://ui.perfetto.dev/) to visualize the GPU timeline.
