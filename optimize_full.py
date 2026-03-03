"""
ResNet-50 Full Optimization Suite: Profile → Diagnose → Optimize → Measure
===========================================================================
Applies progressive optimizations and measures each:
  1. Baseline (FP32, NCHW, eager)
  2. channels_last memory format (eliminate layout conversions)
  3. FP16 half precision (2x less memory bandwidth, Tensor Core acceleration)
  4. torch.compile (graph capture, kernel fusion, overhead elimination)
  5. All combined: channels_last + FP16 + torch.compile

Each step is profiled and benchmarked to show exactly what changes.
"""

import torch
import torchvision.models as models
from torch.profiler import profile, ProfilerActivity
import time
import json
from collections import OrderedDict


def benchmark(model, x, warmup=50, iters=300, label=""):
    """Measure avg inference latency in ms."""
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    torch.cuda.synchronize()

    # Use CUDA events for precise GPU timing
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        start_event.record()
        for _ in range(iters):
            model(x)
        end_event.record()
    torch.cuda.synchronize()

    elapsed_ms = start_event.elapsed_time(end_event)
    avg_ms = elapsed_ms / iters
    return avg_ms


def profile_and_print(model, x, label, top_n=10):
    """Profile and print top CUDA kernels."""
    with torch.no_grad():
        for _ in range(5):
            model(x)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
        with torch.no_grad():
            model(x)
        torch.cuda.synchronize()

    print(f"\n{'─'*80}")
    print(f"  PROFILE: {label}")
    print(f"{'─'*80}")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=top_n))

    trace_name = f"trace_{label.lower().replace(' ', '_').replace('+', '_')}.json"
    prof.export_chrome_trace(trace_name)
    return prof


def main():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")

    results = OrderedDict()

    # ──────────────────────────────────────────────────────────────────────────
    # 1. BASELINE: FP32, NCHW, eager mode
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  [1/5] BASELINE: FP32 + NCHW + Eager")
    print("=" * 80)

    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).eval()
    x_bs1 = torch.randn(1, 3, 224, 224, device=device)
    x_bs32 = torch.randn(32, 3, 224, 224, device=device)

    profile_and_print(model, x_bs1, "Baseline bs=1")
    results["Baseline (bs=1)"] = benchmark(model, x_bs1, label="Baseline bs=1")
    results["Baseline (bs=32)"] = benchmark(model, x_bs32, label="Baseline bs=32")
    print(f"  Latency bs=1:  {results['Baseline (bs=1)']:.3f} ms")
    print(f"  Latency bs=32: {results['Baseline (bs=32)']:.3f} ms")

    # ──────────────────────────────────────────────────────────────────────────
    # 2. CHANNELS_LAST: Eliminate NCHW→NHWC conversions
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  [2/5] CHANNELS_LAST: NHWC memory format")
    print("=" * 80)

    model_cl = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).eval()
    model_cl = model_cl.to(memory_format=torch.channels_last)
    x_cl_1 = x_bs1.to(memory_format=torch.channels_last)
    x_cl_32 = x_bs32.to(memory_format=torch.channels_last)

    profile_and_print(model_cl, x_cl_1, "channels_last bs=1")
    results["channels_last (bs=1)"] = benchmark(model_cl, x_cl_1)
    results["channels_last (bs=32)"] = benchmark(model_cl, x_cl_32)
    print(f"  Latency bs=1:  {results['channels_last (bs=1)']:.3f} ms")
    print(f"  Latency bs=32: {results['channels_last (bs=32)']:.3f} ms")

    # ──────────────────────────────────────────────────────────────────────────
    # 3. FP16: Half precision (Tensor Core acceleration)
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  [3/5] FP16: Half Precision")
    print("=" * 80)

    model_fp16 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).half().eval()
    x_fp16_1 = torch.randn(1, 3, 224, 224, device=device, dtype=torch.float16)
    x_fp16_32 = torch.randn(32, 3, 224, 224, device=device, dtype=torch.float16)

    profile_and_print(model_fp16, x_fp16_1, "FP16 bs=1")
    results["FP16 (bs=1)"] = benchmark(model_fp16, x_fp16_1)
    results["FP16 (bs=32)"] = benchmark(model_fp16, x_fp16_32)
    print(f"  Latency bs=1:  {results['FP16 (bs=1)']:.3f} ms")
    print(f"  Latency bs=32: {results['FP16 (bs=32)']:.3f} ms")

    # ──────────────────────────────────────────────────────────────────────────
    # 4. TORCH.COMPILE: Graph capture + kernel fusion
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  [4/5] TORCH.COMPILE: Graph optimization")
    print("=" * 80)

    model_compiled = torch.compile(model, mode="reduce-overhead")
    # Warmup compilation
    with torch.no_grad():
        model_compiled(x_bs1)
        model_compiled(x_bs32)

    results["torch.compile (bs=1)"] = benchmark(model_compiled, x_bs1)
    results["torch.compile (bs=32)"] = benchmark(model_compiled, x_bs32)
    print(f"  Latency bs=1:  {results['torch.compile (bs=1)']:.3f} ms")
    print(f"  Latency bs=32: {results['torch.compile (bs=32)']:.3f} ms")

    # ──────────────────────────────────────────────────────────────────────────
    # 5. ALL COMBINED: channels_last + FP16 + torch.compile
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  [5/5] FULL: channels_last + FP16 + torch.compile")
    print("=" * 80)

    model_full = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).half().eval()
    model_full = model_full.to(memory_format=torch.channels_last)
    model_full = torch.compile(model_full, mode="reduce-overhead")

    x_full_1 = torch.randn(1, 3, 224, 224, device=device, dtype=torch.float16).to(memory_format=torch.channels_last)
    x_full_32 = torch.randn(32, 3, 224, 224, device=device, dtype=torch.float16).to(memory_format=torch.channels_last)

    # Warmup compilation
    with torch.no_grad():
        model_full(x_full_1)
        model_full(x_full_32)

    profile_and_print(model_full, x_full_1, "Full optimized bs=1")
    results["Full optimized (bs=1)"] = benchmark(model_full, x_full_1)
    results["Full optimized (bs=32)"] = benchmark(model_full, x_full_32)
    print(f"  Latency bs=1:  {results['Full optimized (bs=1)']:.3f} ms")
    print(f"  Latency bs=32: {results['Full optimized (bs=32)']:.3f} ms")

    # ──────────────────────────────────────────────────────────────────────────
    # FINAL RESULTS TABLE
    # ──────────────────────────────────────────────────────────────────────────
    print("\n\n" + "=" * 80)
    print("  FINAL RESULTS — ResNet-50 Inference Optimization on " + gpu_name)
    print("=" * 80)

    baseline_1 = results["Baseline (bs=1)"]
    baseline_32 = results["Baseline (bs=32)"]

    print(f"\n{'Configuration':<40} {'bs=1 (ms)':>10} {'Speedup':>8} {'bs=32 (ms)':>11} {'Speedup':>8}")
    print("─" * 80)
    for key, val in results.items():
        if "bs=1" in key:
            bs32_key = key.replace("bs=1", "bs=32")
            bs32_val = results.get(bs32_key, 0)
            name = key.replace(" (bs=1)", "")
            speedup_1 = baseline_1 / val
            speedup_32 = baseline_32 / bs32_val if bs32_val > 0 else 0
            print(f"  {name:<38} {val:>8.3f}ms {speedup_1:>7.2f}x {bs32_val:>9.3f}ms {speedup_32:>7.2f}x")

    print(f"\n  Throughput at bs=32:")
    print(f"    Baseline:       {32000/baseline_32:>8.1f} img/s")
    print(f"    Fully optimized:{32000/results['Full optimized (bs=32)']:>8.1f} img/s")
    print(f"    Improvement:    {(32000/results['Full optimized (bs=32)'])/(32000/baseline_32):>8.2f}x")

    # Save results as JSON for documentation
    with open("benchmark_results.json", "w") as f:
        json.dump({
            "gpu": gpu_name,
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "results": {k: round(v, 3) for k, v in results.items()}
        }, f, indent=2)
    print("\nResults saved to benchmark_results.json")


if __name__ == "__main__":
    main()
