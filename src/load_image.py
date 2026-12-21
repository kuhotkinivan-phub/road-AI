from PIL import Image
import torch
from torchvision import transforms


image_path = "data/raw/images/EuroSAT_RGB/Highway/Highway_1.jpg"

image = Image.open(image_path)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

tensor = transform(image)

print("Исходный размер:", image.size)
print("Размер Tensor:", tensor.shape)
print("Минимальное значение:", tensor.min().item())
print("Максимальное значение:", tensor.max().item())