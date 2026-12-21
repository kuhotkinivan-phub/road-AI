import numpy as np
import rasterio
import matplotlib.pyplot as plt


input_file = "data/raw/srtm/N55E037.hgt"


with rasterio.open(input_file) as src:
    elevation = src.read(1).astype(float)

pixel_size = 30

dz_dy, dz_dx = np.gradient(
    elevation,
    pixel_size,
    pixel_size
)

slope = np.sqrt(dz_dx ** 2 + dz_dy ** 2)

slope_degrees = np.degrees(
    np.arctan(slope)
)


plt.figure(figsize=(10, 8))

plt.imshow(
    slope_degrees,
    cmap="terrain"
)

plt.colorbar(
    label="Уклон, градусы"
)

plt.title("Карта уклона местности")

plt.axis("off")

plt.show()