import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


# =========================
# ФАЙЛЫ
# =========================

srtm_file = "data/raw/srtm/N55E037.hgt"
water_file = "data/raw/srtm/water_extent_moscow.tif"
built_file = (
    "data/raw/srtm/built/"
    "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_R3_C21.tif"
)


# =========================
# SRTM — ВЫСОТА И УКЛОН
# =========================

with rasterio.open(srtm_file) as src:

    elevation = src.read(1).astype(float)

    srtm_transform = src.transform
    srtm_crs = src.crs
    srtm_shape = elevation.shape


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

with rasterio.open(water_file) as src:

    water = src.read(1)

    water_transform = src.transform
    water_crs = src.crs


water_resampled = np.zeros(
    srtm_shape,
    dtype=np.uint8
)

reproject(
    source=water,
    destination=water_resampled,

    src_transform=water_transform,
    src_crs=water_crs,

    dst_transform=srtm_transform,
    dst_crs=srtm_crs,

    resampling=Resampling.nearest
)

water_mask = water_resampled > 0


# =========================
# ЗАСТРОЙКА
# =========================

with rasterio.open(built_file) as src:

    built = src.read(1).astype(float)

    built_transform = src.transform
    built_crs = src.crs


built_resampled = np.zeros(
    srtm_shape,
    dtype=np.float32
)

reproject(
    source=built,
    destination=built_resampled,

    src_transform=built_transform,
    src_crs=built_crs,

    dst_transform=srtm_transform,
    dst_crs=srtm_crs,

    resampling=Resampling.average
)


# 10000 м² = площадь ячейки 100 × 100 м
# Переводим застроенную площадь в долю ячейки

built_fraction = np.clip(
    built_resampled / 10000.0,
    0,
    1
)


# =========================
# ШТРАФ ЗА ЗАСТРОЙКУ
# =========================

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


# Вода полностью исключается

suitability[water_mask] = 0


suitability = np.clip(
    suitability,
    0,
    100
)


# =========================
# СТАТИСТИКА
# =========================

print("Объединение факторов завершено!")

print()
print("Площадь воды:",
      water_mask.mean() * 100,
      "%")

print("Застроенная площадь:",
      np.mean(built_fraction > 0) * 100,
      "%")

print("Средняя доля застройки:",
      built_fraction.mean() * 100,
      "%")

print()
print("Минимальная пригодность:",
      suitability.min())

print("Максимальная пригодность:",
      suitability.max())

print("Средняя пригодность:",
      suitability.mean())