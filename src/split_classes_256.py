import numpy as np


INPUT_FILE = "data/processed/training_classes_256.npz"

TRAIN_FILE = "data/processed/training_classes_256_train.npz"
TEST_FILE = "data/processed/training_classes_256_test.npz"

TEST_SIZE = 300

np.random.seed(42)


print("Загрузка данных...")

data = np.load(INPUT_FILE)

X = data["X"]
Y = data["Y"]

print("X:", X.shape)
print("Y:", Y.shape)


# =========================
# ПЕРЕМЕШИВАЕМ УЧАСТКИ
# =========================

indices = np.arange(
    len(X)
)

np.random.shuffle(
    indices
)


# =========================
# РАЗДЕЛЕНИЕ
# =========================

test_indices = indices[:TEST_SIZE]

train_indices = indices[TEST_SIZE:]


X_train = X[train_indices]
Y_train = Y[train_indices]

X_test = X[test_indices]
Y_test = Y[test_indices]


# =========================
# ПРОВЕРКА
# =========================

print()
print("Обучающая выборка:")
print("X:", X_train.shape)
print("Y:", Y_train.shape)

print()
print("Тестовая выборка:")
print("X:", X_test.shape)
print("Y:", Y_test.shape)


# =========================
# СОХРАНЕНИЕ
# =========================

np.savez_compressed(
    TRAIN_FILE,
    X=X_train,
    Y=Y_train
)

np.savez_compressed(
    TEST_FILE,
    X=X_test,
    Y=Y_test
)


print()
print("Разделение завершено!")

print()
print("Обучающие данные:")
print(TRAIN_FILE)

print()
print("Тестовые данные:")
print(TEST_FILE)