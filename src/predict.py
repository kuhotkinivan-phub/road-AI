import torch
from PIL import Image
from torchvision import transforms

from unet import UNet


# Используем CPU
device = torch.device("cpu")


# Создаём модель
model = UNet().to(device)

# Загружаем обученные веса
model.load_state_dict(
    torch.load(
        "models/unet_roads.pth",
        map_location=device
    )
)

# Переводим модель в режим проверки
model.eval()


# Берём изображение
image_path = (
    "data/raw/deepglobe/dataset/datasetdg/ROAD/"
    "training/images/100034_sat.jpg"
)

image = Image.open(image_path).convert("RGB")


# Подготавливаем изображение
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

tensor = transform(image).unsqueeze(0).to(device)


# Получаем предсказание
with torch.no_grad():
    prediction = model(tensor)

# Превращаем результат в вероятность
probability = torch.sigmoid(prediction)

# Делаем бинарную маску
mask = (probability > 0.5).float()


print("Изображение:", image_path)
print("Размер входа:", tensor.shape)
print("Размер предсказания:", mask.shape)
print("Минимум:", probability.min().item())
print("Максимум:", probability.max().item())
print("Средняя вероятность дороги:", probability.mean().item())

print("Проверка завершена!")