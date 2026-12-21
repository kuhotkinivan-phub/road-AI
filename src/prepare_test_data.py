import numpy as np


INPUT_FILE = "data/processed/training_data.npz"

TRAIN_FILE = "data/processed/training_classes_train.npz"
TEST_FILE = "data/processed/test_classes.npz"

TEST_SIZE = 300

rng = np.random.default_rng(42)


print("Загрузка исходного датасета...")

data = np.load(INPUT_FILE)

X = data["X"]
Y = data["Y"][:, 0]


print("Всего участков:", len(X))


# Перемешиваем участки
indices = np.arange(len(X))
rng.shuffle(indices)


# 300 участков оставляем для теста
test_indices = indices[:TEST_SIZE]

# Остальные идут на обучение
train_indices = indices[TEST_SIZE:]


X_train = X[train_indices]
Y_train = Y[train_indices]

X_test = X[test_indices]
Y_test = Y[test_indices]


# Переводим пригодность в 3 класса
def make_classes(Y):

    classes = np.zeros_like(
        Y,
        dtype=np.int64
    )

    classes[Y < 0.50] = 0

    classes[
        (Y >= 0.50) &
        (Y < 0.90)
    ] = 1

    classes[Y >= 0.90] = 2

    return classes


Y_train = make_classes(Y_train)
Y_test = make_classes(Y_test)


# Сохраняем
np.savez_compressed(
    TRAIN_FILE,
    X=X_train,
    Y=Y_train[:, np.newaxis]
)

np.savez_compressed(
    TEST_FILE,
    X=X_test,
    Y=Y_test[:, np.newaxis]
)


print()
print("Обучающая выборка:")
print("X:", X_train.shape)
print("Y:", Y_train.shape)

print()
print("Тестовая выборка:")
print("X:", X_test.shape)
print("Y:", Y_test.shape)


# Распределение тестовых классов
total = Y_test.size

bad = np.sum(Y_test == 0)
medium = np.sum(Y_test == 1)
good = np.sum(Y_test == 2)


print()
print("Классы тестовой выборки:")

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


print()
print("Тестовая выборка сохранена:")
print(TEST_FILE)