from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms


class RoadDataset:
    def __init__(self, images_folder, masks_folder):
        self.images_folder = Path(images_folder)
        self.masks_folder = Path(masks_folder)

        self.image_files = sorted(self.images_folder.glob("*"))

        self.image_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize(
                (128, 128),
                interpolation=transforms.InterpolationMode.NEAREST
            ),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image_path = self.image_files[index]

        mask_name = image_path.stem.replace("_sat", "_mask")
        mask_path = self.masks_folder / f"{mask_name}.png"

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = self.image_transform(image)
        mask = self.mask_transform(mask)

        mask = (mask > 0).float()

        return image, mask


if __name__ == "__main__":

    dataset = RoadDataset(
        "data/raw/deepglobe/dataset/datasetdg/ROAD/training/images",
        "data/raw/deepglobe/dataset/datasetdg/ROAD/training/masks"
    )

    image, mask = dataset[0]

    print("Всего изображений:", len(dataset))
    print("Изображение:", image.shape)
    print("Маска:", mask.shape)
    print("Минимум маски:", mask.min().item())
    print("Максимум маски:", mask.max().item())