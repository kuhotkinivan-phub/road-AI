from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms


# Папка с изображениями
folder = Path("data/raw/images/EuroSAT_RGB/Highway")


# Преобразование изображений
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# Находим все JPG-файлы
image_files = list(folder.glob("*.jpg"))

print("Найдено изображений:", len(image_files))


# Загружаем первые 5 изображений
for image_path in image_files[:5]:

    image = Image.open(image_path)

    tensor = transform(image)

    print(
        image_path.name,
        "→",
        tensor.shape
    )