import torch
import numpy as np

print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("CUDA:", torch.cuda.is_available())
print("Устройство: CPU")