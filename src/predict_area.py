import sys
from pathlib import Path

import torch
import numpy as np

from unet_classes import UNetClasses
from prepare_area import prepare_area


if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys._MEIPASS)
else:
    BASE_DIR = Path(__file__).resolve().parent.parent


MODEL_FILE = BASE_DIR / "models" / "unet_classes_split.pth"


def predict_area(latitude, longitude, bounds=None):

    # Загружаем модель
    model = UNetClasses()

    model.load_state_dict(
        torch.load(
            MODEL_FILE,
            map_location="cpu"
        )
    )

    model.eval()

    # Получаем данные территории
    model_input, area_transform = prepare_area(
        latitude,
        longitude,
        bounds
    )

    # Превращаем NumPy → PyTorch
    x = torch.from_numpy(
        model_input
    ).unsqueeze(0).float()

    # Предсказание модели
    with torch.no_grad():
        output = model(x)

    prediction = torch.argmax(
        output,
        dim=1
    ).squeeze(0).numpy()

    # Проценты классов
    bad_percent = np.mean(
        prediction == 0
    ) * 100

    medium_percent = np.mean(
        prediction == 1
    ) * 100

    good_percent = np.mean(
        prediction == 2
    ) * 100

    # =========================
    # ФАКТОРЫ ТЕРРИТОРИИ
    # =========================

    slope = model_input[0] * 35.0
    water = model_input[1]
    built = model_input[2]

    mean_slope = slope.mean()
    max_slope = slope.max()

    water_percent = np.mean(
        water > 0
    ) * 100

    built_percent = built.mean() * 100

    # =========================
    # ОБЪЯСНЕНИЕ
    # =========================

    explanation = []

    # Уклон
    if mean_slope <= 5:
        explanation.append(
            "🟢 Средний уклон небольшой."
        )
    elif mean_slope <= 10:
        explanation.append(
            "🟡 Средний уклон умеренный."
        )
    else:
        explanation.append(
            "🔴 Средний уклон высокий."
        )

    # Вода
    if water_percent < 1:
        explanation.append(
            "🟢 Воды практически нет."
        )
    elif water_percent < 5:
        explanation.append(
            "🟡 На территории присутствуют небольшие участки воды."
        )
    else:
        explanation.append(
            "🔴 Значительная часть территории покрыта водой."
        )

    # Застройка
    if built_percent < 10:
        explanation.append(
            "🟢 Уровень застройки низкий."
        )
    elif built_percent < 30:
        explanation.append(
            "🟡 Застройка присутствует, но занимает умеренную площадь."
        )
    else:
        explanation.append(
            "🔴 Уровень застройки высокий."
        )

    # Общий вывод
    if good_percent >= 70:
        final_text = (
            "Территория хорошо подходит "
            "для проектирования новой дороги."
        )
    elif good_percent >= 30:
        final_text = (
            "Территория частично подходит "
            "для проектирования новой дороги."
        )
    else:
        final_text = (
            "Территория имеет низкую пригодность "
            "для проектирования новой дороги."
        )

    # =========================
    # ВЫВОД
    # =========================

    print()
    print("=" * 50)
    print("АНАЛИЗ ТЕРРИТОРИИ")
    print("=" * 50)

    print(
        f"\nПригодность: {good_percent:.2f}%"
    )

    print(
        f"\n🔴 Непригодно: {bad_percent:.2f}%"
    )

    print(
        f"🟡 Условно пригодно: {medium_percent:.2f}%"
    )

    print(
        f"🟢 Пригодно: {good_percent:.2f}%"
    )

    print("\nФакторы территории:")

    print(
        f"Средний уклон: {mean_slope:.2f}°"
    )

    print(
        f"Максимальный уклон: {max_slope:.2f}°"
    )

    print(
        f"Площадь воды: {water_percent:.2f}%"
    )

    print(
        f"Средняя доля застройки: {built_percent:.2f}%"
    )

    print("\nПочему?")

    for reason in explanation:
        print(reason)

    print(
        f"\nИтог: {final_text}"
    )

    print("=" * 50)

    return {
        "suitability": float(good_percent),
        "bad_percent": float(bad_percent),
        "medium_percent": float(medium_percent),
        "good_percent": float(good_percent),
        "mean_slope": float(mean_slope),
        "max_slope": float(max_slope),
        "water_percent": float(water_percent),
        "built_percent": float(built_percent),
        "explanation": explanation,
        "final_text": final_text,
        "prediction": prediction.tolist(),
        "bounds": bounds,
    }


if __name__ == "__main__":

    predict_area(
    55.7558,
    37.6173,
    {
        "north": 55.77375,
        "south": 55.7381944,
        "east": 37.6348611,
        "west": 37.5993056
    }
)