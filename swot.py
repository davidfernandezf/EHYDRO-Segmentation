# =============================================================================
# WATER SURFACE ELEVATION FROM SWOT PIXC
# =============================================================================
#
#   search_passes(zone, start, end)     SWOT passes of the period (no login needed)
#   process_passes(zone, passes, masks)
#                                       processes the passes that are not in the
#                                       database output/<zone>/swot_<zone>.xlsx (or
#                                       that were processed with another pixel
#                                       selection); with save_points=True it also
#                                       saves the water pixels of each pass in a
#                                       GeoPackage (output/<zone>/swot_points/)
#   read_swot(zone, start, end)         valid elevations from the database
#
# Processing of each pass:
#   1. PIXC water pixels (classes 3, 4 and 5: water near land, open water and
#      dark water) inside:
#        - the Sentinel-1 water mask of the closest date, without its shoreline
#          (1 pixel of 10 m), if a mask is given (default option);
#        - otherwise, the whole reservoir outline (article method). With a low
#          reservoir, the outline includes dry bed that SWOT may take as water,
#          which biases the elevation;
#   2. bright land pixels and pixels with any "bad" bit in geolocation_qual or
#      classification_qual are excluded;
#   3. elevation = height - tides (solid earth, load and pole) - EGM2008 geoid;
#      in Spain the REDNAP elevation (official heights, Alicante datum) is also
#      computed by subtracting the IGN EGM08-REDNAP geoid instead of EGM2008;
#   4. values outside the 2-98 percentiles are removed;
#   5. elevation of the pass = median of the remaining pixels (elevation_m,
#      EGM2008, and elevation_rednap_m, REDNAP; plots and volume use elevation_m);
#   6. temporal check: temporal_ok = False for the passes that deviate more than
#      0.5 m from the elevation interpolated from the neighbouring passes
#      (±30 days), unless another independent pass (from another track, less than
#      2 days apart) gives the same elevation (±0.5 m). This keeps real fast
#      changes, such as a flood peak, that the temporal check would take as errors.
#      With a mask only: dispersed passes (standard deviation of the elevations
#      > 2 m) do not take part in that check, although they can confirm a
#      reliable pass of another track. They are accepted afterwards if their
#      elevation is within 0.5 m of the one interpolated from the neighbouring
#      reliable passes (±30 days); without reliable neighbours they are rejected.
#
# The PIXC files (hundreds of MB) are read in memory and not saved to disk.
# N_THREADS passes are processed at a time; the speed depends mainly on the connection.
# =============================================================================

import contextlib
import re
import sqlite3
import struct
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import earthaccess
import h5py
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as reproject_points
from shapely import contains_xy
from tqdm import tqdm

from constants import OUTPUT_DIR
from reservoirs import reservoir_outline

PRODUCT = "SWOT_L2_HR_PIXC_D"
WATER_CLASSES = [3, 4, 5]
QUALITY_FLAGS = ["geolocation_qual", "classification_qual"]
TIDES = ["solid_earth_tide", ("load_tide_fes", "load_tide_got"), "pole_tide"]
PERCENTILES = (2, 98)
TEMPORAL_THRESHOLD_M = 0.5     # temporal check (None to disable it)
TEMPORAL_WINDOW_DAYS = 30
CONFIRMATION_DAYS = 2          # another track within these days can confirm an elevation
MAX_STD_M = 2.0                # more dispersed passes are checked against the reliable ones (mask only)
N_THREADS = 4                  # passes downloaded at a time at first (each one uses RAM); halved
                               # automatically for the passes whose download fails for a while
RETRY_WAIT_S = 30              # wait before retrying those passes
DOWNLOAD_TIMEOUT_S = (60, 300)  # s to connect, and s without receiving any data (a slow download is not cut)
REDNAP_GEOID = Path(__file__).parent / "geoid" / "es_ign_egm08-rednap.tif"   # IGN, via PROJ-data


# -----------------------------------------------------------------------------
# READING ONE PASS
# -----------------------------------------------------------------------------

def _file_info(name):
    """Cycle, pass, tile, date and version from the PIXC file name."""
    m = re.search(r"PIXC_(\d+)_(\d+)_(\d+[LR])_(\d{8}T\d{6})_(\d{8}T\d{6})_([A-Z0-9]+)_(\d+)", name)
    if not m:
        return {"file": name, "pass_id": name, "version": -1}
    cycle, pass_number, tile, t0, t1, crid, version = m.groups()
    return {"file": name, "datetime": pd.to_datetime(t0, format="%Y%m%dT%H%M%S"),
            "cycle": int(cycle), "pass": int(pass_number), "tile": tile, "version": int(version),
            "pass_id": f"{int(cycle):03d}_{int(pass_number):03d}_{tile}_{t0}_{t1}_{crid}"}


def _name(granule):
    links = [Path(urlparse(e).path).name for e in granule.data_links()]
    return next((e for e in links if e.endswith(".nc")), links[0])


def _variable(group, name, rows=slice(None)):
    """PIXC variable (only the requested rows); in float variables the _FillValue becomes NaN."""
    if name not in group:
        return None
    v = np.asarray(group[name][rows])
    fill = group[name].attrs.get("_FillValue")
    if np.issubdtype(v.dtype, np.floating) and fill is not None:
        v = np.where(v == np.asarray(fill).item(), np.nan, v)
    return v


def _no_bad_bits(group, name, rows):
    """True for the pixels without any "bad" bit in the quality flag (None if it cannot be applied)."""
    if name not in group:
        return None
    ds = group[name]
    masks = np.atleast_1d(ds.attrs.get("flag_masks", []))
    meanings = ds.attrs.get("flag_meanings", b"")
    meanings = (meanings.decode() if isinstance(meanings, bytes) else str(meanings)).split()
    if len(masks) == 0 or len(masks) != len(meanings):
        warnings.warn(f"{name}: no flag_masks/flag_meanings; quality filter not applied.")
        return None
    bad = 0
    for m, s in zip(masks, meanings):
        if "bad" in s.lower().replace("-", "_").split("_"):
            bad |= int(m)
    if bad == 0:
        return None
    v = np.asarray(ds[rows])
    fill = ds.attrs.get("_FillValue")
    valid = np.ones(v.shape, bool) if fill is None else v != np.asarray(fill).item()
    return valid & ((np.where(valid, v, 0).astype(np.uint64) & np.uint64(bad)) == 0)


_GEOID = {}


def _rednap_geoid(lon, lat):
    """EGM08-REDNAP geoid undulation (m) by bilinear interpolation; NaN outside the grid."""
    if not _GEOID:
        with rasterio.open(REDNAP_GEOID) as src:
            _GEOID.update(grid=src.read(1).astype(float), t=~src.transform)
    grid = _GEOID["grid"]
    col, row = _GEOID["t"] * (np.asarray(lon, float), np.asarray(lat, float))
    col, row = col - 0.5, row - 0.5                    # position relative to the cell centres
    c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
    inside = (c0 >= 0) & (r0 >= 0) & (c0 < grid.shape[1] - 1) & (r0 < grid.shape[0] - 1)
    c0, r0 = np.where(inside, c0, 0), np.where(inside, r0, 0)
    dx, dy = col - c0, row - r0
    n = (grid[r0, c0] * (1 - dx) * (1 - dy) + grid[r0, c0 + 1] * dx * (1 - dy)
         + grid[r0 + 1, c0] * (1 - dx) * dy + grid[r0 + 1, c0 + 1] * dx * dy)
    return np.where(inside, n, np.nan)


def _inside_mask(path, lon, lat):
    """True for the points that fall on the water of the Sentinel-1 mask, removing 1 shoreline pixel."""
    with rasterio.open(path) as src:
        water = src.read(1) == 1
        x, y = reproject_points("EPSG:4326", src.crs, lon, lat)
        col, row = ~src.transform * (np.asarray(x), np.asarray(y))
    interior = water.copy()                    # 1-pixel erosion (4-connected neighbours)
    interior[1:, :] &= water[:-1, :]
    interior[:-1, :] &= water[1:, :]
    interior[:, 1:] &= water[:, :-1]
    interior[:, :-1] &= water[:, 1:]
    row, col = np.floor(row).astype(int), np.floor(col).astype(int)
    inside = (row >= 0) & (col >= 0) & (row < water.shape[0]) & (col < water.shape[1])
    res = np.zeros(len(row), bool)
    res[inside] = interior[row[inside], col[inside]]
    return res


def _pass_elevation(remote_file, name, outline, points=False, mask=None):
    """Elevation of one pass (EGM2008 and REDNAP): median of the reservoir water pixels.
    mask = (date, path) of the Sentinel-1 mask that limits the pixels; None = whole outline."""
    row = {**_file_info(name), "valid": False,
           "s1_mask": "contour" if mask is None else f"{pd.Timestamp(mask[0]):%Y-%m-%d}"}
    with h5py.File(BytesIO(remote_file.read()), "r") as h5:
        pc = h5["pixel_cloud"]
        x0, y0, x1, y1 = outline.bounds
        # PIXC pixels are sorted along the flight line, so the reservoir pixels
        # lie in a range of rows: the other variables are read only there.
        lat = _variable(pc, "latitude")
        band = np.flatnonzero((lat >= y0) & (lat <= y1))
        if band.size == 0:
            return row
        rows = slice(band[0], band[-1] + 1)
        lat, lon, h = lat[rows], _variable(pc, "longitude", rows), _variable(pc, "height", rows)
        ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(h) & (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
        ok &= np.isin(_variable(pc, "classification", rows), WATER_CLASSES)
        bright_land = _variable(pc, "bright_land_flag", rows)
        if bright_land is not None:
            ok &= np.nan_to_num(bright_land.astype(float)) == 0
        for flag in QUALITY_FLAGS:
            no_bad = _no_bad_bits(pc, flag, rows)
            if no_bad is not None:
                ok &= no_bad
        idx = np.flatnonzero(ok)
        idx = idx[contains_xy(outline, lon[idx], lat[idx])]
        if mask is not None and idx.size:
            idx = idx[_inside_mask(mask[1], lon[idx], lat[idx])]
        if idx.size == 0:
            return row

        height = h[idx].astype(float)                  # ellipsoidal height without tides
        for names in TIDES:
            for n in (names if isinstance(names, tuple) else (names,)):
                tide = _variable(pc, n, rows)
                if tide is not None:
                    height -= tide[idx]
                    break
        elevation = height - _variable(pc, "geoid", rows)[idx]            # EGM2008
        elevation_rednap = height - _rednap_geoid(lon[idx], lat[idx])     # REDNAP

    use = np.isfinite(elevation)
    if use.sum() >= 10:
        low, high = np.percentile(elevation[use], PERCENTILES)
        use &= (elevation >= low) & (elevation <= high)
    if not use.any():
        return row
    elevation, elevation_rednap = elevation[use], elevation_rednap[use]
    rednap = float(np.median(elevation_rednap)) if np.isfinite(elevation_rednap).all() else np.nan
    if points:   # pixels used for the elevation of the pass
        row["_points"] = pd.DataFrame({"lon": lon[idx][use], "lat": lat[idx][use],
                                       "elevation_m": elevation, "elevation_rednap_m": elevation_rednap})
    return {**row, "valid": True, "elevation_m": float(np.median(elevation)), "elevation_rednap_m": rednap,
            "mean_m": float(np.mean(elevation)), "std_m": float(np.std(elevation)), "n_points": int(elevation.size)}


# -----------------------------------------------------------------------------
# DATABASE
# -----------------------------------------------------------------------------

def swot_path(zone):
    return OUTPUT_DIR / zone / f"swot_{zone}.xlsx"


def _read_db(zone):
    path = swot_path(zone)
    db = pd.read_excel(path) if path.exists() else pd.DataFrame(columns=["file", "valid", "datetime", "elevation_m"])
    if "datetime" in db:
        db["datetime"] = pd.to_datetime(db["datetime"])
    return db


def _flag(db):
    """temporal_ok column: valid passes that pass the temporal check (step 6)."""
    for c in ["datetime", "elevation_m", "version", "pass_id", "valid", "pass", "std_m", "s1_mask"]:
        if c not in db:
            db[c] = np.nan
    db = db.sort_values(["datetime", "version"]).drop_duplicates("file", keep="last").copy()
    db["temporal_ok"] = False
    valid = db["valid"].eq(True) & db["elevation_m"].notna()
    # For each pass, the latest version of the product is used.
    use = db[valid].sort_values("version").drop_duplicates("pass_id", keep="last").sort_values("datetime")
    # With a mask, dispersed passes do not take part in the check (they can only confirm a
    # reliable one): they are checked afterwards against the reliable ones.
    with_mask = use["s1_mask"].fillna("contour").astype(str).ne("contour")
    dispersed = with_mask & (use["std_m"] > MAX_STD_M)
    reliable, scattered = use[~dispersed], use[dispersed]
    if len(reliable):
        ok = _confirmed(reliable, temporal_check(reliable["datetime"], reliable["elevation_m"]), use)
        db.loc[reliable.index, "temporal_ok"] = ok
        db.loc[scattered.index, "temporal_ok"] = _agree(scattered, reliable[ok])
    return db


def _save_db(zone, db):
    # The temporal check is applied separately to the passes of each pixel selection.
    if "s1_mask" not in db:
        db["s1_mask"] = np.nan
    with_mask = db["s1_mask"].fillna("contour").astype(str).ne("contour")
    db = pd.concat([_flag(d) for d in (db[with_mask].copy(), db[~with_mask].copy()) if not d.empty])
    columns = ["datetime", "elevation_m", "elevation_rednap_m", "temporal_ok", "valid", "n_points", "std_m", "mean_m",
               "s1_mask", "cycle", "pass", "tile", "version", "pass_id", "file"]
    db = db[[c for c in columns if c in db]].sort_values("datetime")
    swot_path(zone).parent.mkdir(parents=True, exist_ok=True)
    db.to_excel(swot_path(zone), index=False)


_SRS_4326 = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
             'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]')


def _write_gpkg(path, points, datetime):
    """Point GeoPackage (EPSG:4326) written with sqlite3, without GDAL or geopandas."""
    path.unlink(missing_ok=True)
    layer = "water_points"
    header = struct.pack("<2sBBi", b"GP", 0, 1, 4326)              # GeoPackage header without envelope
    geoms = [header + struct.pack("<BIdd", 1, 1, x, y) for x, y in zip(points["lon"], points["lat"])]
    with contextlib.closing(sqlite3.connect(path)) as con, con:
        con.execute("PRAGMA application_id = 1196444487")          # 'GPKG'
        con.execute("PRAGMA user_version = 10200")
        con.executescript(f"""
            CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY,
                organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL, description TEXT);
            CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
                identifier TEXT UNIQUE, description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER);
            CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL,
                m TINYINT NOT NULL, CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name));
            CREATE TABLE {layer} (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom POINT, lon DOUBLE, lat DOUBLE,
                elevation_m DOUBLE, elevation_rednap_m DOUBLE, datetime TEXT);""")
        con.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)", [
            ("Undefined cartesian SRS", -1, "NONE", -1, "undefined", None),
            ("Undefined geographic SRS", 0, "NONE", 0, "undefined", None),
            ("WGS 84 geodetic", 4326, "EPSG", 4326, _SRS_4326, None)])
        con.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id)"
                    " VALUES (?, 'features', ?, ?, ?, ?, ?, 4326)",
                    (layer, layer, float(points["lon"].min()), float(points["lat"].min()),
                     float(points["lon"].max()), float(points["lat"].max())))
        con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'POINT', 4326, 0, 0)", (layer,))
        con.executemany(f"INSERT INTO {layer} (geom, lon, lat, elevation_m, elevation_rednap_m, datetime) "
                        "VALUES (?,?,?,?,?,?)",
                        [(g, float(x), float(y), float(e), None if np.isnan(r) else float(r), datetime)
                         for g, x, y, e, r in zip(geoms, points["lon"], points["lat"],
                                                  points["elevation_m"], points["elevation_rednap_m"])])


def _save_points(zone, row):
    """GeoPackage with the water pixels of one pass (lon, lat, EGM2008 and REDNAP elevation)."""
    points = row.pop("_points")
    folder = OUTPUT_DIR / zone / "swot_points"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{Path(row['file']).stem}_water_points.gpkg"
    try:
        _write_gpkg(path, points, str(row.get("datetime")))
    except Exception as exc:
        print(f"  {path.name}: the GeoPackage could not be saved ({type(exc).__name__}: {exc})")


def search_passes(zone, start, end):
    """SWOT passes of the period (no login needed). None if there is no connection."""
    outline = reservoir_outline(zone)
    try:
        granules = earthaccess.search_data(
            short_name=PRODUCT, bounding_box=tuple(outline.bounds),
            temporal=(f"{pd.Timestamp(start):%Y-%m-%d} 00:00:00", f"{pd.Timestamp(end):%Y-%m-%d} 23:59:59"))
    except Exception as exc:
        print(f"Could not query SWOT in NASA Earthdata ({type(exc).__name__}: {exc}).\n"
              "Only the passes already saved are used.")
        return None
    names = [_name(g) for g in granules]
    return pd.DataFrame({"granule": granules, "file": names,
                         "datetime": [_file_info(n).get("datetime", pd.NaT) for n in names]})


def process_passes(zone, passes, masks=None, save_points=False):
    """
    Process the passes missing from the database.
    masks: {file: (date, path)} with the Sentinel-1 mask of each pass, or None to
    use the whole outline (article method). With masks, passes without a mask are
    not processed (they are retried when there is a nearby Sentinel-1 date).
    """
    if passes is None or passes.empty:
        return
    outline = reservoir_outline(zone)
    db = _read_db(zone)
    selection = dict(zip(db["file"], db["s1_mask"].fillna("contour").astype(str))) if "s1_mask" in db else {}
    selection = {f: selection.get(f, "contour") for f in db["file"]}
    folder = OUTPUT_DIR / zone / "swot_points"
    valid = set(db.loc[db["valid"].eq(True), "file"])

    def pending(file):
        if masks is None:
            wanted = "contour"
        elif file in masks:
            wanted = f"{pd.Timestamp(masks[file][0]):%Y-%m-%d}"
        else:
            return False                       # no nearby Sentinel-1 date: left for later
        if selection.get(file) != wanted:
            return True
        return save_points and file in valid and not (folder / f"{Path(file).stem}_water_points.gpkg").exists()

    new = passes[passes["file"].map(pending)]
    no_mask = 0 if masks is None else int((~passes["file"].isin(masks)).sum())
    db = db[~db["file"].isin(new["file"])]
    print(f"SWOT {zone}: {len(passes)} passes in the period, {len(passes) - len(new) - no_mask} already "
          f"processed" + (f", {no_mask} without a nearby Sentinel-1 date" if no_mask else "")
          + f"; processing {len(new)}.")
    if new.empty:
        return

    earthaccess.login(strategy="interactive", persist=True)   # only if there are passes to download
    rows = []
    n_threads = N_THREADS
    while True:
        timed_out = []

        def process(granule, name):
            remote_file = None
            try:
                remote_file = _download(granule)
                return _pass_elevation(remote_file, name, outline, save_points,
                                       None if masks is None else masks[name])
            except Exception as exc:
                if n_threads > 1 and _is_transient(exc):
                    timed_out.append(name)     # retried below, with fewer downloads at a time
                else:
                    print(f"  {name}: could not be processed ({type(exc).__name__}: {exc}); it will be retried next time")
            finally:
                if remote_file is not None:
                    remote_file.close()

        with ThreadPoolExecutor(n_threads) as threads:
            tasks = threads.map(process, list(new["granule"]), list(new["file"]))
            for i, row in enumerate(tqdm(tasks, total=len(new), desc=f"SWOT passes ({n_threads} at a time)",
                                         unit="pass"), 1):
                if row is not None:
                    if "_points" in row:
                        _save_points(zone, row)
                    rows.append(row)
                if i % 10 == 0 or i == len(new):   # saved every 10 passes in case the run is interrupted
                    parts = [d for d in (db, pd.DataFrame(rows)) if not d.empty]
                    if parts:
                        _save_db(zone, pd.concat(parts, ignore_index=True))

        if not timed_out:
            break
        n_threads = max(1, n_threads // 2)
        new = new[new["file"].isin(timed_out)]
        print(f"  {len(new)} passes could not be downloaded (slow connection or NASA server busy); "
              f"retrying them {n_threads} at a time in {RETRY_WAIT_S} s.")
        time.sleep(RETRY_WAIT_S)


_sessions = threading.local()


def _download(granule):
    """Whole PIXC file in memory, from NASA Earthdata. A slow download is never cut: it only
    fails if the connection cannot be opened or no data arrive for DOWNLOAD_TIMEOUT_S seconds
    (earthaccess.open stopped any file that took more than 5 minutes)."""
    if not hasattr(_sessions, "session"):            # one authenticated session per thread
        _sessions.session = earthaccess.get_requests_https_session()
    links = granule.data_links()
    url = next((u for u in links if urlparse(u).path.endswith(".nc")), links[0])
    data = BytesIO()
    with _sessions.session.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_S) as response:
        response.raise_for_status()
        for chunk in response.iter_content(1 << 20):
            data.write(chunk)
    data.seek(0)
    return data


def _is_transient(exc):
    """Errors that usually go away by retrying: time-outs and cut connections (slow or unstable
    connection) and temporary NASA server errors (500, 502, 503, 504)."""
    status = getattr(exc, "status", None) or getattr(getattr(exc, "response", None), "status_code", None)
    kind = type(exc).__name__
    return (isinstance(exc, (TimeoutError, ConnectionError)) or "Timeout" in kind
            or "Connection" in kind or "ChunkedEncoding" in kind or status in (500, 502, 503, 504))


def read_swot(zone, start=None, end=None, pixels="s1_water"):
    """Valid elevations (temporal check passed) from the database, between start and end.
    pixels = "s1_water" (passes processed with a Sentinel-1 mask) or "contour"."""
    db = _read_db(zone)
    if db.empty:
        return db
    method = db["s1_mask"].fillna("contour").astype(str) if "s1_mask" in db else pd.Series("contour", index=db.index)
    db = db[method.eq("contour") if pixels == "contour" else method.ne("contour")]
    if db.empty:
        return db
    db = _flag(db)                       # always recomputed, with the current rules
    db = db[db["temporal_ok"]]
    if start is not None:
        db = db[db["datetime"] >= pd.Timestamp(start)]
    if end is not None:
        db = db[db["datetime"] < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return db.reset_index(drop=True)


# -----------------------------------------------------------------------------
# TEMPORAL CHECK OF THE ELEVATION SERIES
# -----------------------------------------------------------------------------

def _residuals(t, h, ok, max_days):
    """Difference between each elevation and the one interpolated from the two
    previous and the two next valid passes (median of the combinations)."""
    r = np.full(len(h), np.nan)
    for i in range(len(h)):
        m = ok.copy()
        m[i] = False
        m &= np.abs(t - t[i]) <= max_days
        before = np.where(m & (t < t[i]))[0][-2:]
        after = np.where(m & (t > t[i]))[0][:2]
        pred = [h[a] + (h[b] - h[a]) * (t[i] - t[a]) / (t[b] - t[a]) for a in before for b in after]
        if pred:
            r[i] = h[i] - np.median(pred)
    return r


def _confirmed(passes, ok, all_passes):
    """Recover the passes discarded by the temporal check when another pass (from "all_passes")
    of another track, less than CONFIRMATION_DAYS days apart, gives the same elevation (±TEMPORAL_THRESHOLD_M)."""
    t, h, track = passes["datetime"].to_numpy(), passes["elevation_m"].to_numpy(float), passes["pass"].to_numpy()
    t2, h2, track2 = (all_passes["datetime"].to_numpy(), all_passes["elevation_m"].to_numpy(float),
                      all_passes["pass"].to_numpy())
    ok = ok.copy()
    for i in np.flatnonzero(~ok):
        other = ((np.abs(t2 - t[i]) <= np.timedelta64(CONFIRMATION_DAYS, "D")) & (track2 != track[i])
                 & (np.abs(h2 - h[i]) <= TEMPORAL_THRESHOLD_M))
        ok[i] = other.any()
    return ok


def _agree(scattered, reliable):
    """True for the dispersed passes whose elevation agrees (±TEMPORAL_THRESHOLD_M) with the one
    interpolated from the neighbouring reliable passes; False if there are no reliable neighbours
    before and after."""
    threshold = np.inf if TEMPORAL_THRESHOLD_M is None else TEMPORAL_THRESHOLD_M
    res = np.zeros(len(scattered), bool)
    for k in range(len(scattered)):
        j = pd.concat([reliable, scattered.iloc[[k]]])           # the dispersed pass, in the last position
        t = (j["datetime"].to_numpy() - np.datetime64("2000-01-01")) / np.timedelta64(1, "D")
        order = np.argsort(t, kind="stable")
        r = _residuals(t[order], j["elevation_m"].to_numpy(float)[order], np.ones(len(j), bool),
                       TEMPORAL_WINDOW_DAYS)
        res[k] = np.abs(r[order == len(j) - 1][0]) <= threshold   # NaN (no neighbours) -> False
    return res


def temporal_check(dates, elevations):
    """True for the passes that pass the check; the one with the largest residual is discarded one at a time."""
    order = np.argsort(pd.to_datetime(dates).to_numpy(), kind="stable")
    t = (pd.to_datetime(dates).to_numpy()[order] - np.datetime64("2000-01-01")) / np.timedelta64(1, "D")
    h = np.asarray(elevations, float)[order]
    ok = np.isfinite(h)
    if TEMPORAL_THRESHOLD_M is not None and ok.sum() >= 5:
        while True:
            r = _residuals(t, h, ok, TEMPORAL_WINDOW_DAYS)
            score = np.where(ok & np.isfinite(r), np.abs(r), -1.0)
            i = int(np.argmax(score))
            if score[i] <= TEMPORAL_THRESHOLD_M:
                break
            ok[i] = False
    result = np.empty(len(h), bool)
    result[order] = ok
    return result
