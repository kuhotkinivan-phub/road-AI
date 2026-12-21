import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from unet import UNet
from road_dataset import RoadDataset


# Используем CPU
device = torch.device("cpu")

print("Устройство:", device)


# Загружаем настоящий датасет DeepGlobe
dataset = RoadDataset(
    "data/raw/deepglobe/dataset/datasetdg/ROAD/training/images",
    "data/raw/deepglobe/dataset/datasetdg/ROAD/training/masks"
)

print("Всего изображений:", len(dataset))


# Пока берём только первые 500 изображений
# Это быстрый пробный запуск
dataset = Subset(dataset, range(500))

print("Используем для обучения:", len(dataset))


# Загружаем данные небольшими группами
loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True
)


# Создаём U-Net
model = UNet().to(device)


# Функция ошибки
criterion = nn.BCEWithLogitsLoss()


# Оптимизатор
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# Обучение
epochs = 3

for epoch in range(epochs):

    total_loss = 0

    for images, masks in loader:

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        prediction = model(images)

        loss = criterion(prediction, masks)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    print(
        f"Эпоха {epoch + 1}/{epochs} | "
        f"Ошибка: {average_loss:.4f}"
    )


# Сохраняем обученную модель
torch.save(
    model.state_dict(),
    "models/unet_roads.pth"
)

print("Обучение завершено!")
print("Модель сохранена: models/unet_roads.pth")