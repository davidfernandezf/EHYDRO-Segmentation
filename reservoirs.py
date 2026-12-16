# =============================================================================
# AVAILABLE RESERVOIRS
# =============================================================================
#
# To add a reservoir:
#   1. Save its outline in aois/ (GeoJSON in EPSG:4326).
#   2. Add an entry to ZONES with:
#        - df: centre of each download tile (id, lon, lat); several points if
#          the reservoir does not fit in a single tile;
#        - tile_size: tile side, in 10 m pixels (it must cover the whole
#          reservoir with some margin);
#        - aoi_geojson: outline file.
#   3. Use the same name in ZONE (run_area.py or run_volume_change.py).
# =============================================================================

import json
from pathlib import Path

import pandas as pd
from shapely.geometry import shape
from shapely.ops import unary_union

AOI_DIR = Path(__file__).resolve().parent / "aois"

ZONES = {
    "Peñarroya": {
        "df": pd.DataFrame([{"id": 1, "lon": -2.89218, "lat": 38.97272}]),
        "tile_size": 2048,
        "aoi_geojson": AOI_DIR / "penarroya.geojson",
    },
    "Orellana": {
        "df": pd.DataFrame([{"id": 1, "lon": -5.457065, "lat": 39.048307},
                            {"id": 2, "lon": -5.338830, "lat": 39.050740}]),
        "tile_size": 2048,
        "aoi_geojson": AOI_DIR / "orellana.geojson",
    },
    "Vallehermoso": {
        "df": pd.DataFrame([{"id": 1, "lon": -3.1591418, "lat": 38.8581353}]),
        "tile_size": 512,
        "aoi_geojson": AOI_DIR / "vallehermoso.geojson",
    },
    "Alange": {
        "df": pd.DataFrame([{"id": 1, "lon": -6.242180, "lat": 38.728842}]),
        "tile_size": 1952,
        "aoi_geojson": AOI_DIR / "alange.geojson",
    },
}


def reservoir_outline(zone):
    """Reservoir outline (EPSG:4326): union of all the polygons in its GeoJSON."""
    path = ZONES[zone]["aoi_geojson"]
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    features = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    geometries = [shape(e.get("geometry", e)) for e in features if (e.get("geometry", e) or {}).get("coordinates")]
    outline = unary_union(geometries)
    if outline.is_empty:
        raise ValueError(f"The outline {path} has no polygons.")
    return outline if outline.is_valid else outline.buffer(0)
