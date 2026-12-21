import numpy as np
import rasterio


input_file = "data/raw/srtm/N55E037.hgt"


with rasterio.open(input_file) as src:

    elevation = src.read(1).astype(float)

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


print("Расчёт уклона завершён!")
print("Минимальный уклон:", slope_degrees.min())
print("Максимальный уклон:", slope_degrees.max())
print("Средний уклон:", slope_degrees.mean())