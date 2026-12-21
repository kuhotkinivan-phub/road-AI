import numpy as np


INPUT_FILE = "data/processed/training_data_256.npz"
OUTPUT_FILE = "data/processed/training_classes_256.npz"


print("Загрузка старого датасета...")

data = np.load(INPUT_FILE)

X = data["X"]
Y = data["Y"]

print("X:", X.shape)
print("Y:", Y.shape)


# =========================
# СОЗДАЁМ 3 КЛАССА
# =========================

classes = np.zeros_like(
    Y,
    dtype=np.int64
)

# 0 = непригодно
# 1 = условно пригодно
# 2 = пригодно

classes[
    Y < 0.50
] = 0

classes[
    (Y >= 0.50) &
    (Y < 0.90)
] = 1

classes[
    Y >= 0.90
] = 2


# =========================
# ПРОВЕРКА
# =========================

total = classes.size

bad = (
    classes == 0
).sum()

medium = (
    classes == 1
).sum()

good = (
    classes == 2
).sum()


print()
print("Распределение классов:")

print(
    "Непригодно:",
    bad,
    f"({bad / total * 100:.2f}%)"
)

print(
    "Условно пригодно:",
    medium,
    f"({medium / total * 100:.2f}%)"
)

print(
    "Пригодно:",
    good,
    f"({good / total * 100:.2f}%)"
)


# =========================
# СОХРАНЕНИЕ
# =========================

np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    Y=classes
)

print()
print("Новые метки сохранены:")
print(OUTPUT_FILE)