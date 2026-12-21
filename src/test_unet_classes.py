import torch

from unet_classes import UNetClasses


model = UNetClasses()

x = torch.randn(
    1,
    3,
    128,
    128
)

y = model(x)

print("Вход:", x.shape)
print("Выход:", y.shape)
print(
    "Параметров модели:",
    sum(
        p.numel()
        for p in model.parameters()
    )
)