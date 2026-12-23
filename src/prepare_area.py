import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds


if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys._MEIPASS)
else:
    BASE_DIR = Path(__file__).resolve().parent.parent


SRTM_FILE = BASE_DIR / "data" / "raw" / "srtm" / "N55E037.hgt"

WATER_FILE = BASE_DIR / "data" / "raw" / "srtm" / "water_extent_moscow.tif"

BUILT_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "srtm"
    / "built"
    / "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_R3_C21.tif"
)


def prepare_area(latitude, longitude, bounds=None):

    with rasterio.open(SRTM_FILE) as src:

        elevation = src.read(1).astype(float)

        transform = src.transform
        crs = src.crs


    with rasterio.open(WATER_FILE) as water_src:

        water = water_src.read(1)

        water_transform = water_src.transform
        water_crs = water_src.crs

    with rasterio.open(BUILT_FILE) as built_src:

        built = built_src.read(1)

        built_transform = built_src.transform
        built_crs = built_src.crs

    # Определяем область анализа
    if bounds is not None:

        left = bounds["west"]
        right = bounds["east"]
        bottom = bounds["south"]
        top = bounds["north"]

        window = rasterio.windows.from_bounds(
            left,
            bottom,
            right,
            top,
            transform=transform
        )

        row_start = int(np.floor(window.row_off))
        row_end = int(np.ceil(window.row_off + window.height))

        col_start = int(np.floor(window.col_off))
        col_end = int(np.ceil(window.col_off + window.width))

        area = elevation[
            row_start:row_end,
            col_start:col_end
        ]

        if area.size == 0:
            raise ValueError(
                "Для этой территории пока нет данных в базе."
            )

        source_window = rasterio.windows.Window(
            col_start,
            row_start,
            col_end - col_start,
            row_end - row_start
        )

        original_transform = rasterio.windows.transform(
            source_window,
            transform
        )

        area_transform = rasterio.transform.from_bounds(
            left,
            bottom,
            right,
            top,
            128,
            128
        )

        # Пересчитываем высоты на сетку 128×128
        elevation_resampled = np.zeros(
            (128, 128),
            dtype=np.float32
        )

        reproject(
            source=area,
            destination=elevation_resampled,
            src_transform=original_transform,
            src_crs=crs,
            dst_transform=area_transform,
            dst_crs=crs,
            resampling=Resampling.bilinear
        )

        area = elevation_resampled

    else:

        # Старый режим: фиксированные 128×128 вокруг точки
        row, col = rasterio.transform.rowcol(
            transform,
            longitude,
            latitude
        )

        print("Координаты:", latitude, longitude)
        print("Пиксель:", row, col)

        half = 64

        row_start = row - half
        row_end = row + half

        col_start = col - half
        col_end = col + half

        area = elevation[
            row_start:row_end,
            col_start:col_end
        ]

        window = rasterio.windows.Window(
            col_start,
            row_start,
            128,
            128
        )

        area_transform = rasterio.windows.transform(
            window,
            transform
        )

     # Переводим границы участка из SRTM в систему координат GHS-BUILT-S
    left, bottom, right, top = rasterio.transform.array_bounds(
        128,
        128,
        area_transform
    )

    built_bounds = transform_bounds(
        crs,
        built_crs,
        left,
        bottom,
        right,
        top
    )

    # Получаем окно застройки
    built_window = rasterio.windows.from_bounds(
        *built_bounds,
        transform=built_transform
    )

    built_area = built[
        int(built_window.row_off):int(built_window.row_off + built_window.height),
        int(built_window.col_off):int(built_window.col_off + built_window.width)
    ]
    print(
        "Исходная застройка:",
        built_area.shape
    )

    if built_area.size == 0:
        raise ValueError(
            "Для этой территории пока нет данных в базе."
        )

    # Приводим застройку к сетке SRTM 128×128
    built_resampled = np.zeros(
        (128, 128),
        dtype=np.float32
    )

    reproject(
        source=built_area,
        destination=built_resampled,

        src_transform=rasterio.windows.transform(
            built_window,
            built_transform
        ),
        src_crs=built_crs,

        dst_transform=area_transform,
        dst_crs=crs,

        resampling=Resampling.average
    )

    # Переводим площадь застройки в долю ячейки
    built_area = np.clip(
        built_resampled / 10000.0,
        0,
        1
    )

    print(
        "Застройка:",
        built_area.shape,
        "средняя доля:",
        built_area.mean() * 100,
        "%"
    )


    # Получаем воду для этого же участка
    with rasterio.open(WATER_FILE) as water_src:

        water_window = rasterio.windows.from_bounds(
            *rasterio.transform.array_bounds(
                128,
                128,
                area_transform
            ),
            transform=water_src.transform
        )

        water_area = water_src.read(
            1,
            window=water_window,
            boundless=True,
            fill_value=0
        )

        # Приводим воду к сетке SRTM 128×128
    water_resampled = np.zeros(
        (128, 128),
        dtype=np.uint8
    )

    reproject(
        source=water_area,
        destination=water_resampled,

        src_transform=rasterio.windows.transform(
            water_window,
            water_src.transform
        ),
        src_crs=water_crs,

        dst_transform=area_transform,
        dst_crs=crs,

        resampling=Resampling.nearest
    )

    water_area = water_resampled

    print(
        "Вода:",
        water_area.shape,
        "площадь:",
        np.mean(water_area > 0) * 100,
        "%"
    )
    if area.shape != (128, 128):

        raise ValueError(
            "Выбранная точка находится слишком близко "
            "к границе доступных данных."
        )

    # Расчёт уклона
    pixel_size = 30

    dz_dy, dz_dx = np.gradient(
        area,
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
    # 3 КАНАЛА ДЛЯ U-NET
    # =========================

    slope_channel = np.clip(
        slope_degrees / 35.0,
        0,
        1
    )

    water_channel = (
        water_area > 0
    ).astype(np.float32)

    built_channel = built_area.astype(
        np.float32
    )

    model_input = np.stack(
        [
            slope_channel,
            water_channel,
            built_channel
        ],
        axis=0
    )

    print(
        "Вход модели:",
        model_input.shape
    )

    print()
    print("Участок:", area.shape)
    print(
        "Средний уклон:",
        slope_degrees.mean()
    )
    print(
        "Максимальный уклон:",
        slope_degrees.max()
    )

    return model_input, area_transform

if __name__ == "__main__":
        
    prepare_area(
        55.7558,
         37.6173
    )