// =========================
// КАРТА LEAFLET
// =========================

const map = L.map("map").setView(
    [55.7558, 37.6173],
    10
);
let locationMarker = null;

let selectedMarker = null;

let mapRotation = 0;

const rotateButton =
    document.getElementById("rotateButton");
const mapWarning =
    document.getElementById("mapWarning");

rotateButton.addEventListener("click", function () {

    mapRotation += 90;

    if (mapRotation >= 360) {
        mapRotation = 0;
    }

    document.getElementById("map").style.transform =
        "rotate(" + mapRotation + "deg)";
    if (mapRotation === 0) {
    mapWarning.classList.remove("show");
    } else {
    mapWarning.classList.add("show");
    }


    if (mapRotation === 0) {

        map.dragging.enable();
        map.scrollWheelZoom.enable();
        map.doubleClickZoom.enable();
        map.boxZoom.enable();
        map.keyboard.enable();

    } else {

        map.dragging.disable();
        map.scrollWheelZoom.disable();
        map.doubleClickZoom.disable();
        map.boxZoom.disable();
        map.keyboard.disable();

    }

});
L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    {
        attribution: "Sources: Esri, Maxar, Earthstar Geographics, and the GIS User Community"
    }
).addTo(map);

let analysisRectangle = null;

function createPredictionLayer(
    prediction,
    bounds
) {
    const canvas =
        document.createElement("canvas");

    canvas.width = 128;
    canvas.height = 128;

    const ctx =
        canvas.getContext("2d");

    const imageData =
        ctx.createImageData(128, 128);

    for (let y = 0; y < 128; y++) {

        for (let x = 0; x < 128; x++) {

            const index =
                (y * 128 + x) * 4;

            const value =
                prediction[y][x];

            if (value === 0) {

                // 🔴 Непригодно
                imageData.data[index] = 255;
                imageData.data[index + 1] = 60;
                imageData.data[index + 2] = 60;
                imageData.data[index + 3] = 120;

            } else if (value === 1) {

                // 🟡 Условно пригодно
                imageData.data[index] = 255;
                imageData.data[index + 1] = 210;
                imageData.data[index + 2] = 50;
                imageData.data[index + 3] = 120;

            } else {

                // 🟢 Пригодно
                imageData.data[index] = 60;
                imageData.data[index + 1] = 220;
                imageData.data[index + 2] = 100;
                imageData.data[index + 3] = 120;
            }
        }
    }

    ctx.putImageData(
        imageData,
        0,
        0
    );

    const leafletBounds = [
        [
            bounds.south,
            bounds.west
        ],
        [
            bounds.north,
            bounds.east
        ]
    ];

    return L.imageOverlay(
        canvas.toDataURL(),
        leafletBounds,
        {
            opacity: 0.65,
            interactive: false
        }
    );
}
const latitudeInput = document.getElementById("latitude");
const longitudeInput = document.getElementById("longitude");

const findButton = document.getElementById("findButton");
const locationButton = document.getElementById("locationButton");
const analyzeButton = document.getElementById("analyzeButton");

const predictionButton =
    document.getElementById("predictionButton");

let predictionData = null;
let predictionBounds = null;
let predictionLayer = null;
let predictionVisible = false;

const scoreElement = document.getElementById("score");
const resultStatus = document.getElementById("resultStatus");

const slopeValue = document.getElementById("slopeValue");
const waterValue = document.getElementById("waterValue");
const builtValue = document.getElementById("builtValue");

const explanationText = document.getElementById("explanationText");
function createAnalysisRectangle(latitude, longitude) {
    const size = 0.0355;

    const bounds = [
        [latitude - size / 2, longitude - size / 2],
        [latitude + size / 2, longitude + size / 2]
    ];

    if (analysisRectangle) {
        map.removeLayer(analysisRectangle);
    }

    analysisRectangle = L.rectangle(
        bounds,
        {
            color: "#ffffff",
            weight: 2,
            fillOpacity: 0
        }
    ).addTo(map);

    analysisRectangle.pm.enable();
}

map.on("mousedown", function (event) {
    if (!analysisRectangle) {
        return;
    }

    if (event.originalEvent.button !== 2) {
        return;
    }

    const bounds = analysisRectangle.getBounds();

    if (!bounds.contains(event.latlng)) {
        return;
    }

    rectangleDragging = true;
    rectangleDragStart = event.latlng;
    rectangleStartBounds = bounds;

    map.dragging.disable();

    event.originalEvent.preventDefault();
    event.originalEvent.stopPropagation();
});

map.on("click", function (event) {

    const latitude = event.latlng.lat;
    const longitude = event.latlng.lng;

    latitudeInput.value =
        latitude.toFixed(6);

    longitudeInput.value =
        longitude.toFixed(6);

    if (selectedMarker) {

        selectedMarker.setLatLng(
            [latitude, longitude]
        );

    } else {

        selectedMarker = L.marker(
            [latitude, longitude]
        ).addTo(map);

    }

    createAnalysisRectangle(
        latitude,
        longitude
    );

    resultStatus.textContent =
        "Территория выбрана на карте.";

});


// =========================
// Кнопка «Найти на карте»
// =========================

findButton.addEventListener("click", function () {
    const latitude = Number(latitudeInput.value);
    const longitude = Number(longitudeInput.value);

    if (
        latitudeInput.value === "" ||
        longitudeInput.value === ""
    ) {
        resultStatus.textContent =
            "Введите широту и долготу.";
        return;
    }

    if (
        latitude < -90 ||
        latitude > 90 ||
        longitude < -180 ||
        longitude > 180
    ) {
        resultStatus.textContent =
            "Введите корректные координаты.";
        return;
    }

    map.setView(
        [latitude, longitude],
        14
    );

    if (selectedMarker) {
        selectedMarker.setLatLng(
            [latitude, longitude]
        );
    } else {
        selectedMarker = L.marker(
            [latitude, longitude]
        ).addTo(map);
    }

    resultStatus.textContent =
        "Территория выбрана: " +
        latitude.toFixed(6) +
        ", " +
        longitude.toFixed(6);
})


// =========================
// Кнопка «Моё местоположение»
// =========================

locationButton.addEventListener("click", function () {

    if (!navigator.geolocation) {

        resultStatus.textContent =
            "Ваш браузер не поддерживает геолокацию.";

        return;
    }

    resultStatus.textContent =
        "Определяем ваше местоположение...";


    navigator.geolocation.getCurrentPosition(

        function (position) {

            const latitude =
                position.coords.latitude;

            const longitude =
                position.coords.longitude;


    latitudeInput.value =
        latitude.toFixed(6);

    longitudeInput.value =
        longitude.toFixed(6);


    // Перемещаем карту к пользователю

    map.setView(
        [latitude, longitude],
        14
    );


    // Создаём или перемещаем маркер

    if (locationMarker) {

        locationMarker.setLatLng(
            [latitude, longitude]
        );

    } else {

        locationMarker = L.marker(
            [latitude, longitude]
        ).addTo(map);

        locationMarker.bindPopup(
            "📍 Ваше местоположение"
        );
    }


    resultStatus.textContent =
        "Местоположение определено: " +
        latitude.toFixed(6) +
        ", " +
        longitude.toFixed(6);

        },
        function () {

            resultStatus.textContent =
                "Не удалось получить местоположение. " +
                "Проверьте разрешение браузера.";
        }
    );
});


// =========================
// Кнопка «Анализировать»
// =========================

analyzeButton.addEventListener("click", async function () {
    const latitude = latitudeInput.value;
    const longitude = longitudeInput.value;

    let analysisBounds = null;

    if (analysisRectangle) {
        const bounds = analysisRectangle.getBounds();

        analysisBounds = {
            north: bounds.getNorth(),
            south: bounds.getSouth(),
            east: bounds.getEast(),
            west: bounds.getWest()
        };
    }

    scoreElement.textContent = "—";

    slopeValue.textContent = "—";
    waterValue.textContent = "—";
    builtValue.textContent = "—";

    explanationText.innerHTML = "";

    if (latitude === "" || longitude === "") {
        resultStatus.textContent =
            "Сначала укажите координаты территории.";
        return;
    }

    analyzeButton.disabled = true;

    analyzeButton.textContent =
        "Анализ...";

    resultStatus.textContent =
        "ROAD AI анализирует территорию...";

    try {
        const response = await fetch(
            "https://road-ai-1w1l.onrender.com/analyze",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    latitude: Number(latitude),
                    longitude: Number(longitude),
                    bounds: analysisBounds
                })
            }
        );

        if (!response.ok) {
            const errorData = await response.json();

            throw new Error(
                errorData.detail || "Ошибка сервера: " + response.status
            );
        }

        const data = await response.json();

        predictionData = data.prediction;
        predictionBounds = data.bounds;

        // =========================
        // РЕЗУЛЬТАТ
        // =========================

        scoreElement.textContent =
            data.score.toFixed(2) + "%";

        if (data.score >= 70) {
            resultStatus.textContent =
                "🟢 Высокая пригодность";
        } else if (data.score >= 30) {
            resultStatus.textContent =
                "🟡 Средняя пригодность";
        } else {
            resultStatus.textContent =
                "🔴 Низкая пригодность";
        }

        // =========================
        // ФАКТОРЫ
        // =========================

        slopeValue.textContent =
            data.slope.toFixed(2) + "°";

        waterValue.textContent =
            data.water.toFixed(2) + "%";

        builtValue.textContent =
            data.built.toFixed(2) + "%";

        // =========================
        // ОБЪЯСНЕНИЕ
        // =========================

        explanationText.innerHTML =
            data.explanation
                .map(function (reason) {
                    return "<div>" + reason + "</div>";
                })
                .join("");

        // Показываем итог
        resultStatus.textContent +=
            " " + data.final_text;

    } catch (error) {
        resultStatus.textContent =
            "⚠️ " + error.message;
        console.error(error);
    } finally {

        analyzeButton.disabled = false;

        analyzeButton.textContent =
            "Анализировать территорию";
    }
});
predictionButton.addEventListener(
    "click",
    function () {

        if (!predictionData) {
            resultStatus.textContent =
                "Сначала выполните анализ территории.";
            return;
        }

        const latitude =
            Number(latitudeInput.value);

        const longitude =
            Number(longitudeInput.value);

        if (!predictionVisible) {

            predictionLayer =
                createPredictionLayer(
                    predictionData,
                    predictionBounds
                );

            predictionLayer.addTo(map);

            predictionVisible = true;

            predictionButton.textContent =
                "🗺️ Скрыть пригодность";

        } else {

            if (predictionLayer) {
                map.removeLayer(
                    predictionLayer
                );
            }

            predictionLayer = null;

            predictionVisible = false;

            predictionButton.textContent =
                "🗺️ Показать пригодность";
        }
    }
);