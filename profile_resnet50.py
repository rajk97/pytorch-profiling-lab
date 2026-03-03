"""
ResNet-50 Inference Profiling on GPU
====================================
Profile a ResNet-50 forward pass to identify CUDA kernel bottlenecks.
Uses PyTorch Profiler to capture GPU activity and report top kernels by time.
"""

import torch
import torchvision.models as models
from torch.profiler import profile, ProfilerActivity

def main():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type != "cuda":
        print("WARNING: No CUDA device found. Profiling on CPU instead.")

    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).eval()
    x = torch.randn(1, 3, 224, 224, device=device)

    # Warmup (important: first CUDA call has overhead from context init)
    with torch.no_grad():
        for _ in range(3):
            model(x)
    torch.cuda.synchronize()

    # Profile
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        with torch.no_grad():
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Results
    print("\n" + "=" * 80)
    print("TOP 15 OPERATORS BY CUDA TIME")
    print("=" * 80)
    print(prof.key_averages().table(sort_by="cuda_time_total" if device.type == "cuda" else "cpu_time_total", row_limit=15))

    print("\n" + "=" * 80)
    print("TOP 10 OPERATORS BY CPU TIME")
    print("=" * 80)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

    # Export chrome trace for visualization
    trace_path = "resnet50_trace.json"
    prof.export_chrome_trace(trace_path)
    print(f"\nChrome trace exported to: {trace_path}")
    print("Open chrome://tracing in Chrome and load this file to visualize the trace.\n")

if __name__ == "__main__":
    main()
