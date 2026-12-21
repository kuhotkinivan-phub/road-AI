import numpy as np
import torch

from unet_classes import UNetClasses


DATA_FILE = "data/processed/training_classes_balanced.npz"
MODEL_FILE = "models/unet_classes.pth"


print("Загрузка данных...")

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


print()
print("Проверка участков...")
print()


with torch.no_grad():

    outputs = model(X)

    predictions = torch.argmax(
        outputs,
        dim=1
    )


for i in [0, 100, 300, 500, 700, 900]:

    prediction = predictions[i].numpy()
    target = Y[i]

    total = prediction.size

    pred_bad = np.sum(prediction == 0)
    pred_medium = np.sum(prediction == 1)
    pred_good = np.sum(prediction == 2)

    true_bad = np.sum(target == 0)
    true_medium = np.sum(target == 1)
    true_good = np.sum(target == 2)

    accuracy = np.mean(
        prediction == target
    )


    print(
        f"Участок: {i}"
    )

    print(
        f"Прогноз: "
        f"🔴 {pred_bad / total * 100:.1f}% | "
        f"🟡 {pred_medium / total * 100:.1f}% | "
        f"🟢 {pred_good / total * 100:.1f}%"
    )

    print(
        f"Правильно: "
        f"🔴 {true_bad / total * 100:.1f}% | "
        f"🟡 {true_medium / total * 100:.1f}% | "
        f"🟢 {true_good / total * 100:.1f}%"
    )

    print(
        f"Точность пикселей: "
        f"{accuracy * 100:.2f}%"
    )

    print()