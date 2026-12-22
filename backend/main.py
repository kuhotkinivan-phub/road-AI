from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import torch
import numpy as np
from rasterio.transform import array_bounds

from src.unet_classes import UNetClasses
from src.prepare_area import prepare_area


MODEL_FILE = "models/unet_classes_split.pth"


# =========================
# ЗАГРУЗКА МОДЕЛИ
# =========================

model = UNetClasses()

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location="cpu"
    )
)

model.eval()


# =========================
# FASTAPI
# =========================

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://kuhotkinivan-phub.github.io"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Bounds(BaseModel):
    north: float
    south: float
    east: float
    west: float


class Coordinates(BaseModel):
    latitude: float
    longitude: float
    bounds: Bounds


@app.get("/")
def root():

    return {
        "status": "ok",
        "message": "ROAD AI backend работает!"
    }


@app.post("/analyze")
def analyze(coordinates: Coordinates):

    # Получаем реальные данные территории
    try:
        model_input, area_transform = prepare_area(
            coordinates.latitude,
            coordinates.longitude,
            coordinates.bounds.model_dump()
        )
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Для этой территории пока нет данных в базе. Пожалуйста, вернитесь позже."
        )

    # NumPy → PyTorch
    x = torch.from_numpy(
        model_input
    ).unsqueeze(0).float()

    # Прогноз модели
    with torch.no_grad():

        output = model(x)

    prediction = torch.argmax(
        output,
        dim=1
    ).squeeze(0).numpy()

    # =========================
    # ПРОЦЕНТЫ
    # =========================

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
    # ФАКТОРЫ
    # =========================

    slope = model_input[0] * 35.0
    water = model_input[1]
    built = model_input[2]

    mean_slope = float(
        slope.mean()
    )

    max_slope = float(
        slope.max()
    )

    water_percent = float(
        np.mean(water > 0) * 100
    )

    built_percent = float(
        built.mean() * 100
    )

    # =========================
    # ОБЪЯСНЕНИЕ
    # =========================

    explanation = []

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

    # =========================
    # ИТОГ
    # =========================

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
    # ОТВЕТ САЙТУ
    # =========================

        # =========================
    # ТОЧНЫЕ ГРАНИЦЫ УЧАСТКА
    # =========================

    west, south, east, north = array_bounds(
        128,
        128,
        area_transform
    )

    return {

        "status": "ok",

        "latitude": coordinates.latitude,
        "longitude": coordinates.longitude,

        "bounds": {
            "west": west,
            "south": south,
            "east": east,
            "north": north
        },

        "score": round(good_percent, 2),

        "bad_percent": round(bad_percent, 2),
        "medium_percent": round(medium_percent, 2),
        "good_percent": round(good_percent, 2),

        "slope": round(mean_slope, 2),
        "max_slope": round(max_slope, 2),

        "water": round(water_percent, 2),
        "built": round(built_percent, 2),

        "explanation": explanation,

        "final_text": final_text,

        "prediction": prediction.tolist()
    }