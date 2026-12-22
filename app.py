import webview
from pathlib import Path

from core.bridge import Bridge


html_file = Path(__file__).parent / "app" / "index.html"

bridge = Bridge()

webview.create_window(
    "ROAD AI",
    html_file.as_uri(),
    js_api=bridge,
    width=1400,
    height=900
)

webview.start()