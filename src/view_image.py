from PIL import Image
from pathlib import Path

folder = Path("data/raw/images/EuroSAT_RGB/Highway")

image_path = next(folder.glob("*.jpg"))

image = Image.open(image_path)

print("Файл:", image_path)
print("Размер:", image.size)
print("Формат:", image.format)

image.show()