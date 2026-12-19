"""Embed the pinned open-source map libraries instead of depending on CDNs.

Basemap imagery still comes from the selected tile provider. The draw tools,
rectangles, controls and candidate geometry can load without the public
JavaScript CDNs. The bundled license texts are in assets/map.
"""
from functools import lru_cache
from pathlib import Path
import base64

ASSETS = Path(__file__).resolve().parent / "assets" / "map"


@lru_cache(maxsize=8)
def data_url(name, mime):
    data = base64.b64encode((ASSETS / name).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def bundle_map(map_object, draw=None):
    # Each map has its own dependency configuration.
    map_object.default_js = [
        ("leaflet", data_url("leaflet.js", "application/javascript")),
        ("jquery", data_url("jquery.slim.min.js", "application/javascript")),
    ]
    map_object.default_css = [
        ("leaflet_css", data_url("leaflet.css", "text/css")),
    ]
    if draw is not None:
        draw.default_js = [
            ("leaflet_draw_js", data_url("leaflet.draw.js", "application/javascript")),
        ]
        draw.default_css = [
            ("leaflet_draw_css", data_url("leaflet.draw.css", "text/css")),
        ]
    return map_object
