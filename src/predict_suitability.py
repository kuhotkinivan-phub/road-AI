import numpy as np
import torch
import matplotlib.pyplot as plt

from unet import UNet


DATA_FILE = "data/processed/training_data.npz"
MODEL_FILE = "models/unet_suitability.pth"

device = torch.device("cpu")


# =========================
# ЗАГРУЗКА ДАННЫХ
# =========================

data = np.load(DATA_FILE)

X = data["X"]
Y = data["Y"]
print()
print("Проверка нового датасета:")
print("Минимум Y:", Y.min())
print("Максимум Y:", Y.max())
print("Среднее Y:", Y.mean())
print("Доля значений ниже 0.5:", (Y < 0.5).mean())
print("Доля значений выше 0.9:", (Y > 0.9).mean())

# Проверим несколько разных участков

samples = [0, 100, 300, 500, 700, 900]


# =========================
# ЗАГРУЗКА МОДЕЛИ
# =========================

model = UNet(
    in_channels=3,
    out_channels=1
).to(device)

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location=device
    )
)
print()
print("Модель загружена из:", MODEL_FILE)

model_sum = sum(
    p.detach().sum().item()
    for p in model.parameters()
)

print("Сумма параметров модели:", model_sum)

model.eval()


# =========================
# ПРОВЕРКА
# =========================

for sample in samples:

    input_data = torch.tensor(
        X[sample:sample + 1],
        dtype=torch.float32
    ).to(device)

    real = Y[sample, 0]

    with torch.no_grad():

        raw_prediction = model(
            input_data
        )

        print(
            "До sigmoid:",
            round(raw_prediction.min().item(), 4),
            "до",
            round(raw_prediction.max().item(), 4)
        )

        prediction = torch.sigmoid(
            raw_prediction
        )

    prediction = prediction[
        0, 0
    ].cpu().numpy()

    difference = np.abs(
        prediction - real
    )

    print()
    print("Участок:", sample)

    print(
        "Исходная пригодность:",
        round(real.mean() * 100, 2),
        "%"
    )

    print(
        "Прогноз U-Net:",
        round(prediction.mean() * 100, 2),
        "%"
    )

    print(
        "Минимум прогноза:",
        round(prediction.min(), 4)
    )

    print(
        "Максимум прогноза:",
        round(prediction.max(), 4)
    )

    print(
        "Средняя ошибка:",
        round(difference.mean(), 4)
    )