import numpy as np
import rasterio
import matplotlib.pyplot as plt


input_file = "data/raw/srtm/N55E037.hgt"


# Загружаем высоту
with rasterio.open(input_file) as src:
    elevation = src.read(1).astype(float)


# Размер пикселя примерно 30 метров
pixel_size = 30


# Считаем изменение высоты
dz_dy, dz_dx = np.gradient(
    elevation,
    pixel_size,
    pixel_size
)


# Считаем уклон
slope = np.sqrt(
    dz_dx ** 2 +
    dz_dy ** 2
)

slope_degrees = np.degrees(
    np.arctan(slope)
)


# Создаём оценку пригодности
suitability = np.zeros_like(slope_degrees)


# 0–5 градусов → 100% пригодность
suitability[slope_degrees <= 5] = 100


# 5–10 градусов → постепенно от 100% до 0%
middle = (
    (slope_degrees > 5) &
    (slope_degrees < 10)
)

suitability[middle] = (
    100 -
    (slope_degrees[middle] - 5) * 20
)


# Более 10 градусов → 0%
suitability[slope_degrees >= 10] = 0


print("Карта пригодности рассчитана!")
print("Минимальная пригодность:", suitability.min())
print("Максимальная пригодность:", suitability.max())
print("Средняя пригодность:", suitability.mean())


# Показываем карту
plt.figure(figsize=(10, 8))

plt.imshow(
    suitability,
    cmap="RdYlGn",
    vmin=0,
    vmax=100
)

plt.colorbar(
    label="Пригодность для строительства дороги, %"
)

plt.title(
    "Пригодность территории для строительства новой дороги"
)

plt.axis("off")

plt.show()