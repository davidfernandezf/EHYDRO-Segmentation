# =============================================================================
# SENTINEL-1 WATER SEGMENTATION AND WATER SURFACE AREA
# =============================================================================
#
# Functions used by run_area.py and run_volume_change.py:
#
#   sentinel1_dates(zone, start, end)   dates with an image that covers the whole
#                                       reservoir (metadata only, a few seconds)
#   segment(zone, dates, save)          downloads each image, applies the model
#                                       and computes the water surface area (ha)
#
# Processing of each date (as in the article):
#   1. Daily Sentinel-1 mosaic (GRD, IW, VV+VH) in Google Earth Engine, without
#      mixing passes: descending if it covers the whole reservoir; otherwise
#      ascending; if neither covers it, the date is discarded.
#   2. Download with the cubo library (Montero et al., 2024), at 10 m in UTM, of
#      a tile of tile_size x tile_size pixels centred on each point in
#      reservoirs.py (one single-day cube per date and tile).
#   3. 3x3 median filter in linear scale; VV, VH and VV-VH bands normalised to
#      [-28,-5], [-32,-5] and [4,13] dB.
#   4. DeepLabV3+ / EfficientNet-B7 model (ONNX, on the GPU if there is an
#      NVIDIA one) and probability threshold.
#   5. Area = water pixels inside the reservoir outline (aois/).
#
# For speed, three tasks run at the same time:
#   - N_DOWNLOADS threads download images from GEE and prepare them (steps 1-3);
#   - the main program runs each prepared image through the model (step 4);
#   - another thread writes the GeoTIFFs to disk, if requested (save=True).
# =============================================================================

import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cubo
import ee
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.warp import transform, transform_geom
from shapely.geometry import mapping

try:                                   # OpenCV: same 3x3 median as SciPy, ~50 times faster
    import cv2

    def _median3(a):
        return cv2.medianBlur(a, 3)
except ImportError:
    from scipy.ndimage import median_filter

    def _median3(a):
        return median_filter(a, size=3, mode="reflect")

from areas import water_mask_path
from constants import GEE_PROJECT, OUTPUT_DIR
from onnx_model import load_model
from reservoirs import ZONES, reservoir_outline

RESOLUTION = 10                   # m
FILL = -9999.0                    # no-data value in the download
COVERAGE_MARGIN_M = 30            # tolerance when checking whether the pass covers the reservoir
N_DOWNLOADS = 12                  # images downloaded from GEE at the same time
MINIMUMS = np.array([-28.0, -32.0, 4.0], dtype=np.float32)   # VV, VH, VV-VH (dB)
MAXIMUMS = np.array([-5.0, -5.0, 13.0], dtype=np.float32)

# GEE endpoint designed for many parallel requests.
ee.Initialize(project=GEE_PROJECT, opt_url="https://earthengine-highvolume.googleapis.com")

_model, _input = None, None              # the model is only loaded if there are dates to segment


# -----------------------------------------------------------------------------
# 1. SENTINEL-1 IN GOOGLE EARTH ENGINE
# -----------------------------------------------------------------------------

def _tiles(zone):
    """For each point of the reservoir: GEE search area and UTM download grid."""
    cfg = ZONES[zone]
    side = int(cfg["tile_size"])
    tiles = []
    for _, p in cfg["df"].iterrows():
        lat, lon = float(p["lat"]), float(p["lon"])
        epsg = f"EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1}"
        (x,), (y,) = transform("EPSG:4326", epsg, [lon], [lat])
        # Tile grid: the same one cubo creates (centre rounded to the resolution
        # and 'side' pixels); it is used to georeference the masks.
        x, y = round(x / RESOLUTION) * RESOLUTION, round(y / RESOLUTION) * RESOLUTION
        half = np.ceil(round(side * RESOLUTION / 2) / RESOLUTION) * RESOLUTION
        tiles.append({
            "lat": lat, "lon": lon,
            "roi": ee.Geometry.Point([lon, lat]).buffer(side * RESOLUTION / 2).bounds(),
            "crs": epsg,
            "transform": Affine(RESOLUTION, 0, x - half, 0, -RESOLUTION, y + half),
            "side": int(round(2 * half / RESOLUTION)),
        })
    return tiles


def _collection(roi, start, end):
    return (ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(roi)
            .filterDate(str(start)[:10], str(pd.Timestamp(end) + pd.Timedelta(days=1))[:10])
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))


def _daily_mosaic(ic, roi, day):
    """
    VV/VH mosaic of one day without mixing passes. Priority: descending covering
    the reservoir > ascending covering it > partial descending > partial ascending.
    """
    d0 = ee.Date.parse("YYYY-MM-dd", day)
    ic_day = ic.filterDate(d0, d0.advance(1, "day"))
    error = ee.ErrorMargin(COVERAGE_MARGIN_M)

    des = ic_day.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
    asc = ic_day.filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))

    def covers(c):
        return ee.Algorithms.If(c.size().gt(0), c.geometry().contains(roi, error), False)

    des_ok, asc_ok, has_des = covers(des), covers(asc), des.size().gt(0)

    def choose(a, b, c, d):
        return ee.Algorithms.If(des_ok, a, ee.Algorithms.If(asc_ok, b, ee.Algorithms.If(has_des, c, d)))

    sel = ee.ImageCollection(choose(des, asc, des, asc))
    orbit_pass = ee.String(choose("DESCENDING", "ASCENDING", "DESCENDING", "ASCENDING"))
    reason = ee.String(choose("DESCENDING_FULL_COVERAGE", "ASCENDING_FULL_COVERAGE_FALLBACK",
                              "DESCENDING_PARTIAL_NO_FULL_OPTION", "ASCENDING_PARTIAL_NO_FULL_OPTION"))

    sel = sel.sort("system:time_start")
    first = ee.Image(sel.first())
    return (sel.select(["VV", "VH"]).mosaic()
            .unmask(FILL).updateMask(ee.Image(1)).toFloat()
            .set({"date": day, "orbit_pass": orbit_pass, "selection_reason": reason,
                  "relative_orbit": first.get("relativeOrbitNumber_start"),
                  "platform": first.get("platform_number"),
                  "n_products": sel.size(),
                  "roi_covered": sel.geometry().contains(roi, error)}))


def _metadata(t, start, end):
    """Pass chosen each day in a tile and whether it covers the whole reservoir (one single GEE request)."""
    ic = _collection(t["roi"], start, end)
    days = ic.aggregate_array("system:time_start").map(lambda s: ee.Date(s).format("YYYY-MM-dd")).distinct()
    mosaics = ee.ImageCollection(days.map(lambda d: _daily_mosaic(ic, t["roi"], d)))
    columns = ["date", "orbit_pass", "relative_orbit", "platform", "n_products", "selection_reason", "roi_covered"]
    info = ee.Dictionary({c: mosaics.aggregate_array(c) for c in columns}).getInfo()
    return pd.DataFrame(info, columns=columns)


def sentinel1_dates(zone, start, end):
    """
    Sentinel-1 dates between start and end (both included) whose pass covers the
    whole reservoir. Only metadata are queried in GEE (year by year, to stay
    within its limits): no images are downloaded.
    """
    years = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="YS").union([pd.Timestamp(start)])
    spans = [(a, min(b - pd.Timedelta(days=1), pd.Timestamp(end)))
             for a, b in zip(years, list(years[1:]) + [pd.Timestamp(end) + pd.Timedelta(days=1)])]
    valid = None
    for k, t in enumerate(_tiles(zone)):
        table = pd.concat([_metadata(t, a, b) for a, b in spans], ignore_index=True)
        covered = table[table["roi_covered"].eq(True)]
        # A date is valid if the pass covers the reservoir in all its tiles.
        # The pass chosen in each tile is kept (pass_0, pass_1...) to download it.
        if valid is None:
            valid = covered.assign(pass_0=covered["orbit_pass"])
        else:
            valid = valid.merge(covered[["date", "orbit_pass"]].rename(columns={"orbit_pass": f"pass_{k}"}),
                                on="date")

    valid = valid.drop(columns="roi_covered").copy()
    valid["date"] = pd.to_datetime(valid["date"])
    valid = valid.sort_values("date").reset_index(drop=True)
    print(f"Sentinel-1 {zone} {str(start)[:10]} → {str(end)[:10]}: {len(valid)} dates cover the whole reservoir.")
    return valid


def _image(ic, date, orbit_pass):
    """VV/VH mosaic of the day with the pass already chosen in sentinel1_dates."""
    d0 = ee.Date(date.strftime("%Y-%m-%d"))
    sel = (ic.filterDate(d0, d0.advance(1, "day"))
           .filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
           .sort("system:time_start"))
    return (sel.select(["VV", "VH"]).mosaic()
            .unmask(FILL).updateMask(ee.Image(1)).toFloat()
            .set({"system:time_start": d0.millis(), "system:footprint": sel.geometry()}))


def _download(ic, t, date, orbit_pass):
    """VV and VH (dB) of one date and one tile, downloaded with cubo, north up.

    Each call creates a single-day cube, so several dates can be requested
    in parallel."""
    for attempt in range(3):
        try:
            day_cube = cubo.create(
                lat=t["lat"], lon=t["lon"],
                collection=ee.ImageCollection([_image(ic, date, orbit_pass)]),
                bands=["VV", "VH"],
                start_date=date.strftime("%Y-%m-%d"),
                end_date=(date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                edge_size=t["side"], resolution=RESOLUTION, gee=True,
            )
            data = day_cube.isel(time=0).sel(band=["VV", "VH"]).transpose("band", "y", "x").values
            break
        except Exception:          # network error or request limit: try again
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))
    if data.shape != (2, t["side"], t["side"]):
        raise ValueError(f"cubo returned {data.shape[1:]} pixels instead of {t['side']} x {t['side']}")
    # cubo/xee returns the rows from south to north: they are flipped to north up.
    return data[0, ::-1].astype(np.float32), data[1, ::-1].astype(np.float32)


# -----------------------------------------------------------------------------
# 2. PREPROCESSING AND MODEL
# -----------------------------------------------------------------------------

def _median_filter(db):
    """3x3 median in linear scale (no-data pixels do not affect their neighbours)."""
    valid = np.isfinite(db) & (db > FILL + 1)
    if not valid.any():
        return np.full_like(db, FILL)
    linear = np.power(10.0, db / 10.0).astype(np.float32)
    linear[~valid] = np.median(linear[valid])
    filtered = (10.0 * np.log10(np.clip(_median3(linear), 1e-12, None))).astype(np.float32)
    filtered[~valid] = FILL
    return filtered


def _prepare(ic, t, date, orbit_pass):
    """Download one tile and prepare the model input (runs in the download threads)."""
    vv, vh = _download(ic, t, date, orbit_pass)
    valid = np.isfinite(vv) & np.isfinite(vh) & (vv > FILL + 1) & (vh > FILL + 1)
    if not valid.any():
        raise ValueError("image without data")
    # The model is applied with the rows from south to north, as cubo delivers
    # them (as in the article); the order is restored after the model.
    vv, vh, valid = np.ascontiguousarray(vv[::-1]), np.ascontiguousarray(vh[::-1]), valid[::-1]
    vv_f, vh_f = _median_filter(vv), _median_filter(vh)
    x = np.stack((vv_f, vh_f, vv_f - vh_f))                       # 3 x rows x columns
    x = np.where(x <= FILL + 1, np.nan, x)
    x = (np.clip(x, MINIMUMS[:, None, None], MAXIMUMS[:, None, None]) - MINIMUMS[:, None, None]) \
        / (MAXIMUMS - MINIMUMS)[:, None, None]
    x = np.nan_to_num(x, nan=0.5).astype(np.float32)
    return np.ascontiguousarray(x[None]), valid


def _mask(x, valid, threshold):
    """Water mask (1/0), north up."""
    logits = _model.run(None, {_input: x})[0][0, 0]
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    return np.ascontiguousarray(((prob > threshold) & valid).astype(np.uint8)[::-1])


def _rgb(x, valid):
    """Model input as a 3-band image (0-255), north up."""
    rgb = np.clip(x[0] * 255, 0, 255).astype(np.uint8)
    rgb[:, ~valid] = 0
    return np.ascontiguousarray(rgb[:, ::-1])


def _in_parallel(function, tasks, n):
    """Run function(*task) with n threads and yield the results in order,
    keeping n downloads running while the previous one is processed."""
    with ThreadPoolExecutor(n) as threads:
        queue = deque()
        for task in tasks:
            queue.append(threads.submit(function, *task))
            if len(queue) > n:
                yield queue.popleft()
        while queue:
            yield queue.popleft()


# -----------------------------------------------------------------------------
# 3. MOSAIC, WATER SURFACE AREA AND PRODUCTS
# -----------------------------------------------------------------------------

def _merge(tiles, layers):
    """Merge the tiles (masks or images, with rows and columns last) into a
    single grid; where they overlap, the first one wins."""
    if len(tiles) == 1:
        return layers[0], tiles[0]["transform"]
    if len({t["crs"] for t in tiles}) > 1:
        raise ValueError("The tiles of a reservoir must be in the same UTM zone.")
    x0 = min(t["transform"].c for t in tiles)
    y0 = max(t["transform"].f for t in tiles)
    x1 = max(t["transform"].c + t["side"] * RESOLUTION for t in tiles)
    y1 = min(t["transform"].f - t["side"] * RESOLUTION for t in tiles)
    shape = layers[0].shape[:-2] + (int(round((y0 - y1) / RESOLUTION)), int(round((x1 - x0) / RESOLUTION)))
    total = np.zeros(shape, layers[0].dtype)
    for t, layer in reversed(list(zip(tiles, layers))):
        row = int(round((y0 - t["transform"].f) / RESOLUTION))
        col = int(round((t["transform"].c - x0) / RESOLUTION))
        total[..., row:row + layer.shape[-2], col:col + layer.shape[-1]] = layer
    return total, Affine(RESOLUTION, 0, x0, 0, -RESOLUTION, y0)


def _save_products(folder, date, mask, rgb, tr, crs, info):
    """Water mask, model input image (VV, VH, VV-VH) and metadata."""
    folder.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", height=mask.shape[0], width=mask.shape[1], crs=crs, transform=tr,
                   dtype="uint8", compress="deflate", zlevel=1, tiled=True, num_threads="ALL_CPUS")
    with rasterio.open(folder / f"mosaic_{date}.tif", "w", count=1, **profile) as dst:
        dst.write(mask, 1)
    with rasterio.open(folder / f"input_RGB_{date}.tif", "w", count=3, **profile) as dst:
        dst.write(rgb)
        dst.descriptions = ("VV_normalized", "VH_normalized", "VV_minus_VH_normalized")
    with open(folder / f"metadata_{date}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=str)


def _save_water(path, water, tr, crs):
    """Water mask inside the outline (1 = water): SWOT uses it to select its pixels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=water.shape[0], width=water.shape[1], count=1,
                       dtype="uint8", crs=crs, transform=tr, compress="deflate", tiled=True) as dst:
        dst.write(water, 1)


def segment(zone, dates, save=False, threshold=0.5):
    """
    Segment the given dates (table returned by sentinel1_dates) and return a
    table with the water surface area of each one. The water mask inside the
    outline is always saved in output/<zone>/water_s1/water_<date>.tif.

    save=True also saves in output/<zone>/<date>/ the water mask
    (mosaic_<date>.tif), the model input image (input_RGB_<date>.tif) and the
    metadata.
    """
    global _model, _input
    dates = dates.sort_values("date").reset_index(drop=True)
    if dates.empty:
        return pd.DataFrame()
    if _model is None:
        _model, _input = load_model()     # NVIDIA GPU if possible; otherwise CPU

    tiles = _tiles(zone)
    for t in tiles:
        t["ic"] = _collection(t["roi"], dates["date"].min(), dates["date"].max())
    outline = mapping(reservoir_outline(zone))
    aoi_mask = None

    # One task per date and tile: download and preparation in parallel.
    tasks = [(t["ic"], t, row["date"], row[f"pass_{k}"])
             for _, row in dates.iterrows() for k, t in enumerate(tiles)]
    prepared = _in_parallel(_prepare, tasks, N_DOWNLOADS)
    writer = ThreadPoolExecutor(1)            # writes the GeoTIFFs without stopping the model
    writes = []

    rows, t_start = [], time.time()
    print(f"Segmenting {len(dates)} dates x {len(tiles)} tile(s) ({N_DOWNLOADS} downloads at a time)...")
    for i, row in dates.iterrows():
        date = row["date"].strftime("%Y-%m-%d")
        masks, rgbs, error = [], [], None
        for _ in tiles:
            try:
                x, valid = next(prepared).result()
                masks.append(_mask(x, valid, threshold))
                if save:
                    rgbs.append(_rgb(x, valid))
            except Exception as exc:
                error = exc
        if error is not None:
            print(f"  [{i + 1}/{len(dates)}] {date}  discarded ({error})")
            continue

        mask, tr = _merge(tiles, masks)
        if aoi_mask is None:     # reservoir outline on the grid (the same for all dates)
            aoi = transform_geom("EPSG:4326", tiles[0]["crs"], outline)
            aoi_mask = geometry_mask([aoi], out_shape=mask.shape, transform=tr, invert=True)
        water = ((mask == 1) & aoi_mask).astype("uint8")
        pixels = int(water.sum())
        area_m2 = pixels * RESOLUTION * RESOLUTION

        info = {"date": row["date"], "area_ha": area_m2 / 1e4, "area_m2": area_m2, "water_pixels": pixels,
                **{k: row[k] for k in ("orbit_pass", "relative_orbit", "platform", "n_products", "selection_reason")}}
        rows.append(info)
        print(f"  [{i + 1}/{len(dates)}] {date}  {str(row['orbit_pass'])[:3]} R{row['relative_orbit']}  "
              f"{area_m2 / 1e4:8.2f} ha")

        writes.append(writer.submit(_save_water, water_mask_path(zone, date), water, tr, tiles[0]["crs"]))
        if save:
            writes.append(writer.submit(
                _save_products, OUTPUT_DIR / zone / date, date, mask, _merge(tiles, rgbs)[0], tr,
                tiles[0]["crs"], {**info, "zone": zone, "threshold": threshold}))

    for w in writes:      # wait until the GeoTIFFs are written
        w.result()
    writer.shutdown()
    minutes = (time.time() - t_start) / 60
    print(f"Done: {len(rows)} of {len(dates)} dates in {minutes:.1f} min "
          f"({minutes * 60 / max(len(dates), 1):.1f} s per date).")
    if not rows:      # no dates at all: a failure of the process, not of the images
        raise RuntimeError(f"No date could be segmented. Last error: {error!r}")
    return pd.DataFrame(rows)
