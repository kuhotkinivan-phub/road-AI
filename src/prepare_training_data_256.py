import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


# =========================
# ФАЙЛЫ
# =========================

srtm_file = "data/raw/srtm/N55E037.hgt"

water_file = (
    "data/raw/srtm/water_extent_moscow.tif"
)

built_file = (
    "data/raw/srtm/built/"
    "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_R3_C21.tif"
)

output_file = (
    "data/processed/"
    "training_data_256.npz"
)


# =========================
# НАСТРОЙКИ
# =========================

PATCH_SIZE = 256
NUM_PATCHES = 1500

np.random.seed(42)


# =========================
# SRTM
# =========================

print("Загрузка SRTM...")

with rasterio.open(srtm_file) as src:
    elevation = src.read(1).astype(float)
    transform = src.transform
    crs = src.crs
    shape = elevation.shape


pixel_size = 30

dz_dy, dz_dx = np.gradient(
    elevation,
    pixel_size,
    pixel_size
)

slope = np.sqrt(
    dz_dx ** 2 +
    dz_dy ** 2
)

slope_degrees = np.degrees(
    np.arctan(slope)
)


# =========================
# ОЦЕНКА УКЛОНА
# =========================

slope_score = np.zeros_like(
    slope_degrees
)

slope_score[slope_degrees <= 5] = 100

middle = (
    (slope_degrees > 5) &
    (slope_degrees < 10)
)

slope_score[middle] = (
    100 -
    (slope_degrees[middle] - 5) * 20
)

slope_score[slope_degrees >= 10] = 0


# =========================
# ВОДА
# =========================

print("Загрузка воды...")

with rasterio.open(water_file) as src:
    water = src.read(1)
    water_transform = src.transform
    water_crs = src.crs


water_resampled = np.zeros(
    shape,
    dtype=np.uint8
)

reproject(
    source=water,
    destination=water_resampled,
    src_transform=water_transform,
    src_crs=water_crs,
    dst_transform=transform,
    dst_crs=crs,
    resampling=Resampling.nearest
)

water_mask = water_resampled > 0


# =========================
# ЗАСТРОЙКА
# =========================

print("Загрузка застройки...")

with rasterio.open(built_file) as src:
    built = src.read(1).astype(float)
    built_transform = src.transform
    built_crs = src.crs


built_resampled = np.zeros(
    shape,
    dtype=np.float32
)

reproject(
    source=built,
    destination=built_resampled,
    src_transform=built_transform,
    src_crs=built_crs,
    dst_transform=transform,
    dst_crs=crs,
    resampling=Resampling.average
)


built_fraction = np.clip(
    built_resampled / 10000.0,
    0,
    1
)

built_score = (
    100 * (1 - built_fraction)
)


# =========================
# ИТОГОВАЯ ПРИГОДНОСТЬ
# =========================

suitability = (
    slope_score * 0.6 +
    built_score * 0.4
)

suitability[water_mask] = 0

suitability = np.clip(
    suitability,
    0,
    100
)


# =========================
# НОРМАЛИЗАЦИЯ ВХОДОВ
# =========================

slope_input = np.clip(
    slope_degrees / 35.0,
    0,
    1
)

water_input = water_mask.astype(
    np.float32
)

built_input = built_fraction.astype(
    np.float32
)


# =========================
# ПОДГОТОВКА МАССИВОВ
# =========================

X = np.zeros(
    (
        NUM_PATCHES,
        3,
        PATCH_SIZE,
        PATCH_SIZE
    ),
    dtype=np.float32
)

Y = np.zeros(
    (
        NUM_PATCHES,
        1,
        PATCH_SIZE,
        PATCH_SIZE
    ),
    dtype=np.float32
)


# =========================
# СБОР УЧАСТКОВ
# =========================

print("Поиск сбалансированных обучающих участков...")

max_y = shape[0] - PATCH_SIZE
max_x = shape[1] - PATCH_SIZE


# Количество участков
# делим примерно поровну:
# проблемные, средние и хорошие

target_problem = NUM_PATCHES // 3
target_medium = NUM_PATCHES // 3
target_good = (
    NUM_PATCHES -
    target_problem -
    target_medium
)

problem_count = 0
medium_count = 0
good_count = 0

index = 0

attempts = 0
max_attempts = 200000


while index < NUM_PATCHES and attempts < max_attempts:

    attempts += 1

    y = np.random.randint(
        0,
        max_y + 1
    )

    x = np.random.randint(
        0,
        max_x + 1
    )

    # Берём участок
    target_patch = (
        suitability[
            y:y + PATCH_SIZE,
            x:x + PATCH_SIZE
        ] / 100.0
    )

    water_patch = water_input[
        y:y + PATCH_SIZE,
        x:x + PATCH_SIZE
    ]

    slope_patch = slope_input[
        y:y + PATCH_SIZE,
        x:x + PATCH_SIZE
    ]

    mean_score = target_patch.mean()

    # Доля воды
    water_fraction = water_patch.mean()

    # Доля очень крутого рельефа
    steep_fraction = (
        slope_patch > 0.25
    ).mean()


    # =========================
    # ПРОБЛЕМНЫЙ УЧАСТОК
    # =========================
    #
    # Если внутри есть заметная
    # доля воды или сильного уклона

    if (
        water_fraction > 0.02
        or
        steep_fraction > 0.10
        or
        mean_score < 0.60
    ):

        if problem_count >= target_problem:
            continue

        problem_count += 1


    # =========================
    # СРЕДНИЙ УЧАСТОК
    # =========================

    elif mean_score < 0.90:

        if medium_count >= target_medium:
            continue

        medium_count += 1


    # =========================
    # ХОРОШИЙ УЧАСТОК
    # =========================

    else:

        if good_count >= target_good:
            continue

        good_count += 1


    # =========================
    # СОХРАНЕНИЕ УЧАСТКА
    # =========================

    X[index, 0] = slope_input[
        y:y + PATCH_SIZE,
        x:x + PATCH_SIZE
    ]

    X[index, 1] = water_input[
        y:y + PATCH_SIZE,
        x:x + PATCH_SIZE
    ]

    X[index, 2] = built_input[
        y:y + PATCH_SIZE,
        x:x + PATCH_SIZE
    ]

    Y[index, 0] = target_patch

    index += 1


# =========================
# ПРОВЕРКА
# =========================

print()
print("Найдено участков:", index)

print(
    "Проблемные участки:",
    problem_count
)

print(
    "Средние участки:",
    medium_count
)

print(
    "Хорошие участки:",
    good_count
)

if index < NUM_PATCHES:
    print()
    print("ВНИМАНИЕ: не удалось найти нужное количество участков.")


# Если участков меньше, чем нужно,
# обрезаем массивы

X = X[:index]
Y = Y[:index]


# =========================
# СОХРАНЕНИЕ
# =========================

os.makedirs(
    "data/processed",
    exist_ok=True
)

np.savez_compressed(
    output_file,
    X=X,
    Y=Y
)


# =========================
# ИТОГОВАЯ ПРОВЕРКА
# =========================

print()
print("Подготовка завершена!")

print(
    "Размер входных данных:",
    X.shape
)

print(
    "Размер правильных ответов:",
    Y.shape
)

print(
    "Минимум ответа:",
    Y.min()
)

print(
    "Максимум ответа:",
    Y.max()
)

print(
    "Средняя пригодность:",
    Y.mean() * 100,
    "%"
)

print()
print(
    "Файл сохранён:",
    output_file
)