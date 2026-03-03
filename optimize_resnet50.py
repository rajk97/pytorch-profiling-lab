"""
ResNet-50 Optimization: Eliminating NCHW→NHWC Layout Conversions
=================================================================
Observation from profiling (profile_resnet50.py):
  - ~11.7% of CUDA time spent in nchwToNhwcKernel (format conversions)
  - cuDNN internally uses NHWC for Tensor Core ops on Ampere/Ada GPUs
  - If we feed NCHW data, cuDNN must convert EVERY layer

Fix: Use torch.channels_last memory format end-to-end.
  - Model weights stored as NHWC
  - Input tensor stored as NHWC
  - No format conversion kernels needed

This is a real optimization used in production ML systems.
"""

import torch
import torchvision.models as models
from torch.profiler import profile, ProfilerActivity
import time

def profile_model(model, x, label, warmup=10, profile_iters=1):
    """Profile a model and return timing info."""
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    torch.cuda.synchronize()

    # Profile
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        with torch.no_grad():
            for _ in range(profile_iters):
                model(x)
        torch.cuda.synchronize()

    print(f"\n{'='*80}")
    print(f"  {label}")
    print(f"{'='*80}")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))

    # Export trace
    trace_name = f"trace_{label.lower().replace(' ', '_').replace(':', '')}.json"
    prof.export_chrome_trace(trace_name)
    print(f"Trace exported: {trace_name}")

    return prof


def benchmark_latency(model, x, warmup=50, iters=200):
    """Measure average inference latency."""
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            model(x)
    torch.cuda.synchronize()
    end = time.perf_counter()

    avg_ms = (end - start) / iters * 1000
    return avg_ms


def main():
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"cuDNN: {torch.backends.cudnn.version()}")

    # =========================================================================
    # BASELINE: Standard NCHW format
    # =========================================================================
    model_baseline = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).eval()
    x_baseline = torch.randn(1, 3, 224, 224, device=device)

    prof_baseline = profile_model(model_baseline, x_baseline, "BASELINE: NCHW (default)")
    latency_baseline = benchmark_latency(model_baseline, x_baseline)

    # =========================================================================
    # OPTIMIZED: channels_last (NHWC) format — eliminates layout conversions
    # =========================================================================
    model_optimized = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).eval()
    model_optimized = model_optimized.to(memory_format=torch.channels_last)  # Convert weights to NHWC
    x_optimized = torch.randn(1, 3, 224, 224, device=device).to(memory_format=torch.channels_last)  # Input in NHWC

    prof_optimized = profile_model(model_optimized, x_optimized, "OPTIMIZED: channels_last (NHWC)")
    latency_optimized = benchmark_latency(model_optimized, x_optimized)

    # =========================================================================
    # OPTIMIZED v2: channels_last + larger batch (better GPU utilization)
    # =========================================================================
    x_batched = torch.randn(32, 3, 224, 224, device=device).to(memory_format=torch.channels_last)
    x_batched_nchw = torch.randn(32, 3, 224, 224, device=device)

    latency_batch_baseline = benchmark_latency(model_baseline, x_batched_nchw)
    latency_batch_optimized = benchmark_latency(model_optimized, x_batched)

    # =========================================================================
    # RESULTS
    # =========================================================================
    print("\n" + "=" * 80)
    print("  RESULTS SUMMARY")
    print("=" * 80)

    print(f"\n{'Metric':<45} {'Baseline':>12} {'Optimized':>12} {'Speedup':>10}")
    print("-" * 80)
    print(f"{'Latency (bs=1)':<45} {latency_baseline:>10.3f}ms {latency_optimized:>10.3f}ms {latency_baseline/latency_optimized:>9.2f}x")
    print(f"{'Latency (bs=32)':<45} {latency_batch_baseline:>10.3f}ms {latency_batch_optimized:>10.3f}ms {latency_batch_baseline/latency_batch_optimized:>9.2f}x")
    print(f"{'Throughput (bs=32, img/s)':<45} {32000/latency_batch_baseline:>10.1f} {32000/latency_batch_optimized:>10.1f} {'':>10}")

    print("\n" + "=" * 80)
    print("  WHY THIS WORKS")
    print("=" * 80)
    print("""
    cuDNN on Ampere/Ada GPUs uses NHWC layout internally for Tensor Core operations.
    When you pass NCHW tensors (PyTorch default), cuDNN inserts nchwToNhwcKernel
    format conversions BEFORE every convolution and AFTER every convolution output.

    With 53 conv layers in ResNet-50, that's up to 100+ unnecessary memory reshuffles.

    By converting the model and input to channels_last (NHWC) format upfront:
    - Zero format conversion kernels during inference
    - Better memory access patterns for Tensor Cores
    - Reduced GPU memory bandwidth waste
    """)


if __name__ == "__main__":
    main()
