from pathlib import Path
from PIL import Image


images_folder = Path(
    "data/raw/deepglobe/dataset/datasetdg/ROAD/training/images"
)

masks_folder = Path(
    "data/raw/deepglobe/dataset/datasetdg/ROAD/training/masks"
)


image_path = sorted(images_folder.glob("*"))[0]
mask_path = sorted(masks_folder.glob("*"))[0]


image = Image.open(image_path)
mask = Image.open(mask_path)


print("Изображение:")
print("Файл:", image_path.name)
print("Размер:", image.size)
print("Формат:", image.format)


print("\nМаска:")
print("Файл:", mask_path.name)
print("Размер:", mask.size)
print("Формат:", mask.format)