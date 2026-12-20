"""Fail fast if the GPU stack is not usable (run by run_linux.sh before training)."""
import sys

import torch

print(f"python {sys.version.split()[0]}, torch {torch.__version__}, CUDA build {torch.version.cuda}")
if not torch.cuda.is_available():
    print("ERROR: torch cannot see a CUDA GPU. Update the NVIDIA driver (CUDA 13 wheels need a "
          "driver from late 2025 or newer) and run again.")
    sys.exit(1)
p = torch.cuda.get_device_properties(0)
print(f"GPU {p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {p.major}.{p.minor}, "
      f"bf16 {torch.cuda.is_bf16_supported()}")
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
(x @ x).sum().item()
import bitsandbytes  # noqa: E402,F401
import peft  # noqa: E402,F401
import transformers  # noqa: E402

print(f"transformers {transformers.__version__}, peft {peft.__version__}, "
      f"bitsandbytes {bitsandbytes.__version__}: OK")
