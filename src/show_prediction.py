import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from unet_classes import UNetClasses


DATA_FILE = "data/processed/test_classes.npz"
MODEL_FILE = "models/unet_classes_split.pth"

INDEX = 50


print("Загрузка тестового участка...")

data = np.load(DATA_FILE)

X = torch.tensor(
    data["X"],
    dtype=torch.float32
)

Y = data["Y"][:, 0]


print("X:", X.shape)
print("Y:", Y.shape)


print()
print("Загрузка модели...")

model = UNetClasses()

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location="cpu"
    )
)

model.eval()

print("Модель загружена.")


image = X[INDEX:INDEX + 1]

target = Y[INDEX]


print()
print("Обработка участка:", INDEX)


with torch.no_grad():

    output = model(image)

    prediction = torch.argmax(
        output,
        dim=1
    )[0].numpy()


# Цвета классов:
# 0 — красный
# 1 — жёлтый
# 2 — зелёный

cmap = ListedColormap([
    "red",
    "yellow",
    "green"
])


# Считаем распределение классов

total = prediction.size

bad = np.sum(prediction == 0)
medium = np.sum(prediction == 1)
good = np.sum(prediction == 2)


print()
print("Результат U-Net:")

print(
    f"🔴 Непригодно: "
    f"{bad / total * 100:.2f}%"
)

print(
    f"🟡 Условно пригодно: "
    f"{medium / total * 100:.2f}%"
)

print(
    f"🟢 Пригодно: "
    f"{good / total * 100:.2f}%"
)


# Построение карты

plt.figure(figsize=(8, 7))

plt.imshow(
    prediction,
    cmap=cmap,
    vmin=0,
    vmax=2
)

plt.title(
    f"Карта пригодности территории — участок {INDEX}"
)

plt.axis("off")


# Легенда

from matplotlib.patches import Patch

legend_elements = [

    Patch(
        facecolor="red",
        label="Непригодно"
    ),

    Patch(
        facecolor="yellow",
        label="Условно пригодно"
    ),

    Patch(
        facecolor="green",
        label="Пригодно"
    )
]


plt.legend(
    handles=legend_elements,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.08),
    ncol=3
)


plt.tight_layout()

plt.show()