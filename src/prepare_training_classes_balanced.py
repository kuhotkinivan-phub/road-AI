import numpy as np


INPUT_FILE = "data/processed/training_classes.npz"
OUTPUT_FILE = "data/processed/training_classes_balanced.npz"

TARGET_SIZE = 1500


print("Загрузка датасета...")

data = np.load(INPUT_FILE)

X = data["X"]
Y = data["Y"]

print("X:", X.shape)
print("Y:", Y.shape)


# Убираем размерность 1 у маски
Y = Y[:, 0]


# Для каждого участка считаем,
# сколько в нём пикселей каждого класса
class_counts = []

for i in range(len(Y)):

    counts = [
        np.sum(Y[i] == 0),
        np.sum(Y[i] == 1),
        np.sum(Y[i] == 2)
    ]

    class_counts.append(counts)


class_counts = np.array(class_counts)


# Доля каждого класса в каждом участке
class_fractions = (
    class_counts /
    (128 * 128)
)


# Выбираем участки, где определённый класс
# занимает значительную часть изображения

bad_candidates = np.where(
    class_fractions[:, 0] >= 0.10
)[0]

medium_candidates = np.where(
    class_fractions[:, 1] >= 0.30
)[0]

good_candidates = np.where(
    class_fractions[:, 2] >= 0.70
)[0]


print()
print("Кандидаты:")

print(
    "Непригодно:",
    len(bad_candidates)
)

print(
    "Условно пригодно:",
    len(medium_candidates)
)

print(
    "Пригодно:",
    len(good_candidates)
)


# Если кандидатов недостаточно,
# используем повторение участков
rng = np.random.default_rng(42)


def select_indices(candidates, size):

    if len(candidates) == 0:
        raise RuntimeError(
            "Не найдено подходящих участков."
        )

    return rng.choice(
        candidates,
        size=size,
        replace=len(candidates) < size
    )


per_class = TARGET_SIZE // 3


bad_indices = select_indices(
    bad_candidates,
    per_class
)

medium_indices = select_indices(
    medium_candidates,
    per_class
)

good_indices = select_indices(
    good_candidates,
    TARGET_SIZE - 2 * per_class
)


indices = np.concatenate([
    bad_indices,
    medium_indices,
    good_indices
])


rng.shuffle(indices)


X_balanced = X[indices]
Y_balanced = Y[indices]


# Возвращаем размерность маски:
# (N, 1, 128, 128)
Y_balanced = Y_balanced[:, np.newaxis]


print()
print("Новый датасет:")

print(
    "X:",
    X_balanced.shape
)

print(
    "Y:",
    Y_balanced.shape
)


# Считаем итоговое распределение пикселей
total_pixels = Y_balanced.size

bad = np.sum(Y_balanced == 0)
medium = np.sum(Y_balanced == 1)
good = np.sum(Y_balanced == 2)


print()
print("Распределение классов:")

print(
    "Непригодно:",
    bad,
    f"({bad / total_pixels * 100:.2f}%)"
)

print(
    "Условно пригодно:",
    medium,
    f"({medium / total_pixels * 100:.2f}%)"
)

print(
    "Пригодно:",
    good,
    f"({good / total_pixels * 100:.2f}%)"
)


np.savez_compressed(
    OUTPUT_FILE,
    X=X_balanced,
    Y=Y_balanced
)


print()
print("Сбалансированный датасет сохранён:")
print(OUTPUT_FILE)