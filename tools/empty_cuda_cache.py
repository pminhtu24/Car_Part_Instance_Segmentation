import torch
torch.cuda.empty_cache()
print(f"Memory allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GiB")
print(f"Memory reserved: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GiB")