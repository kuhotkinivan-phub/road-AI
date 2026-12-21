import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from unet_classes import UNetClasses


DATA_FILE = "data/processed/training_classes_balanced.npz"
MODEL_FILE = "models/unet_classes.pth"

EPOCHS = 10
BATCH_SIZE = 8
LEARNING_RATE = 0.001


print("Загрузка обучающих данных...")

data = np.load(DATA_FILE)

X = torch.tensor(
    data["X"],
    dtype=torch.float32
)

Y = torch.tensor(
    data["Y"],
    dtype=torch.long
)

# Убираем канал из маски:
# (N, 1, 128, 128) -> (N, 128, 128)
Y = Y[:, 0]


print("X:", X.shape)
print("Y:", Y.shape)


dataset = TensorDataset(X, Y)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


print()
print("Создание модели...")

model = UNetClasses()


# Веса классов.
# Редкие классы получают больший вес.
class_weights = torch.tensor(
    [3.0, 1.5, 1.0],
    dtype=torch.float32
)


criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


print("Начало обучения...")
print()


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for inputs, targets in loader:

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(
            outputs,
            targets
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()


    average_loss = (
        total_loss /
        len(loader)
    )

    print(
        f"Эпоха {epoch + 1}/{EPOCHS} | "
        f"Ошибка: {average_loss:.4f}"
    )


torch.save(
    model.state_dict(),
    MODEL_FILE
)


print()
print("Обучение завершено!")
print("Модель сохранена:")
print(MODEL_FILE)