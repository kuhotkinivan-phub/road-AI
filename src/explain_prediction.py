import numpy as np
import torch

from unet_classes import UNetClasses


DATA_FILE = "data/processed/test_classes.npz"
MODEL_FILE = "models/unet_classes_split.pth"

INDEX = 50


print("Загрузка данных...")

data = np.load(DATA_FILE)

X = torch.tensor(
    data["X"],
    dtype=torch.float32
)


print("Загрузка модели...")

model = UNetClasses()

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location="cpu"
    )
)

model.eval()


image = X[INDEX:INDEX + 1]
# =========================
# АНАЛИЗ ФАКТОРОВ
# =========================

slope = image[0, 0].numpy() * 35.0
water = image[0, 1].numpy()
built = image[0, 2].numpy()

mean_slope = slope.mean()
max_slope = slope.max()

water_percent = water.mean() * 100
built_percent = built.mean() * 100


print("Обработка участка...")


with torch.no_grad():

    output = model(image)

    prediction = torch.argmax(
        output,
        dim=1
    )[0].numpy()


# Количество пикселей

total = prediction.size

bad = np.sum(prediction == 0)
medium = np.sum(prediction == 1)
good = np.sum(prediction == 2)


bad_percent = bad / total * 100
medium_percent = medium / total * 100
good_percent = good / total * 100


# Итоговая оценка —
# доля полностью пригодной территории

suitability = good_percent


print()
print("=" * 50)

print(
    f"АНАЛИЗ ТЕРРИТОРИИ — УЧАСТОК {INDEX}"
)

print("=" * 50)

print()

print(
    f"Общая пригодность: "
    f"{suitability:.1f}%"
)

print()

print(
    f"🔴 Непригодно: "
    f"{bad_percent:.1f}%"
)

print(
    f"🟡 Условно пригодно: "
    f"{medium_percent:.1f}%"
)

print(
    f"🟢 Пригодно: "
    f"{good_percent:.1f}%"
)

print()

print("Факторы территории:")

print(
    f"Средний уклон: "
    f"{mean_slope:.2f}°"
)

print(
    f"Максимальный уклон: "
    f"{max_slope:.2f}°"
)

print(
    f"Площадь воды: "
    f"{water_percent:.2f}%"
)

print(
    f"Средняя доля застройки: "
    f"{built_percent:.2f}%"
)

print()


# =========================
# АВТОМАТИЧЕСКОЕ ОБЪЯСНЕНИЕ
# =========================

print()

print("Причины оценки:")

if mean_slope <= 5:
    print("🟢 Средний уклон небольшой.")

elif mean_slope <= 10:
    print("🟡 Средний уклон умеренный.")

else:
    print("🔴 Средний уклон высокий.")


if water_percent < 1:
    print("🟢 Воды практически нет.")

elif water_percent < 5:
    print("🟡 На территории присутствуют водоёмы.")

else:
    print("🔴 Значительная часть территории покрыта водой.")


if built_percent < 5:
    print("🟢 Уровень застройки низкий.")

elif built_percent < 20:
    print("🟡 Застройка занимает заметную часть территории.")

else:
    print("🔴 Уровень застройки высокий.")


print()

if suitability >= 80:

    print(
        "Итог: территория хорошо подходит "
        "для проектирования новой дороги."
    )

elif suitability >= 50:

    print(
        "Итог: территория условно подходит "
        "для проектирования новой дороги."
    )

else:

    print(
        "Итог: территория имеет низкую "
        "пригодность для проектирования новой дороги."
    )


print()

print("=" * 50)