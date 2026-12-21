import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from unet import UNet


# =========================
# НАСТРОЙКИ
# =========================

DATA_FILE = "data/processed/training_data.npz"
MODEL_FILE = "models/unet_suitability.pth"

EPOCHS = 10
BATCH_SIZE = 8
LEARNING_RATE = 0.001


# =========================
# УСТРОЙСТВО
# =========================

device = torch.device("cpu")

print("Устройство:", device)


# =========================
# ЗАГРУЗКА ДАННЫХ
# =========================

print("Загрузка обучающих данных...")

data = np.load(DATA_FILE)

X = torch.tensor(
    data["X"],
    dtype=torch.float32
)

Y = torch.tensor(
    data["Y"],
    dtype=torch.float32
)

print("X:", X.shape)
print("Y:", Y.shape)


# =========================
# DATASET
# =========================

dataset = TensorDataset(X, Y)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# =========================
# МОДЕЛЬ
# =========================

model = UNet(
    in_channels=3,
    out_channels=1
).to(device)


# =========================
# ФУНКЦИЯ ОШИБКИ
# =========================

mse = torch.nn.MSELoss()
l1 = torch.nn.L1Loss()


def criterion(output, target):

    # Низкая пригодность важнее для обучения,
    # поэтому ошибки на таких участках имеют больший вес
    weight = 1.0 + 6.0 * (1.0 - target) ** 2

    loss_mse = (
        (output - target) ** 2 * weight
    ).mean()

    loss_l1 = (
        torch.abs(output - target) * weight
    ).mean()

    return loss_mse + loss_l1


# =========================
# ОПТИМИЗАТОР
# =========================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================
# ОБУЧЕНИЕ
# =========================

print()
print("Начинаем обучение...")
print()

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for images, targets in loader:

        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        outputs = torch.clamp(
            outputs,
            0,
            1
        )

        loss = criterion(
            outputs,
            targets
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = (
        total_loss / len(loader)
    )

    print(
        f"Эпоха {epoch + 1}/{EPOCHS} | "
        f"Ошибка: {average_loss:.6f}"
    )


# =========================
# СОХРАНЕНИЕ
# =========================

torch.save(
    model.state_dict(),
    MODEL_FILE
)

print()
print("Обучение завершено!")

print(
    "Модель сохранена:",
    MODEL_FILE
)