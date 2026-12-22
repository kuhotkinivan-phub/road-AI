import os
import urllib.request


BASE_URL = "https://github.com/kuhotkinivan-phub/road-AI/releases/download/v1.0-data/"


files = {
    "models/unet_classes_split.pth":
        "unet_classes_split.pth",

    "data/raw/srtm/N55E037.hgt":
        "N55E037.hgt",

    "data/raw/srtm/water_extent_moscow.tif":
        "water_extent_moscow.tif",

    "data/raw/srtm/built/GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_R3_C21.tif":
        "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_R3_C21.tif",
}


for destination, filename in files.items():
    os.makedirs(os.path.dirname(destination), exist_ok=True)

    if os.path.exists(destination):
        print(f"Уже существует: {destination}")
        continue

    url = BASE_URL + filename

    print(f"Скачивание: {filename}")
    urllib.request.urlretrieve(url, destination)
    print(f"Готово: {destination}")

print("Все необходимые данные загружены.")