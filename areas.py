# =============================================================================
# WATER SURFACE AREA DATABASE AND OUTLIER FILTER
# =============================================================================
#
# Each reservoir has its database in output/<zone>/areas_<zone>.xlsx, with one
# row per Sentinel-1 date, and the water mask of each date in
# output/<zone>/water_s1/water_<date>.tif (used by SWOT). Every time dates are
# added, the outlier filter of the article (Figure 6) is applied again to the
# whole series:
#
#   Stage 1: short blocks (2 or 3 consecutive dates within less than 30 days)
#            that deviate more than 15 % from the interpolation between the
#            consistent dates around them.
#   Stage 2: jumps of 20 % or more between consecutive dates; the date that is
#            not supported by its other neighbour (difference <= 20 %) is discarded.
# =============================================================================

import numpy as np
import pandas as pd

from constants import OUTPUT_DIR

JUMP = 20.0           # % change between consecutive dates
SUPPORT = 20.0        # maximum % difference with the neighbour to count as support
DEVIATION = 15.0      # % deviation of a block from the interpolation
MAX_BLOCK = 3         # dates
MAX_BLOCK_DAYS = 30


def _change(a, b):
    """Change (%) of b relative to a."""
    if a == 0:
        return 0.0 if b == 0 else np.inf
    return abs(b - a) / abs(a) * 100


def _difference(a, b):
    """Symmetric difference (%) between a and b."""
    mean = (abs(a) + abs(b)) / 2
    return 0.0 if mean == 0 else abs(a - b) / mean * 100


def detect_outliers(dates, areas):
    """Return {position: reason} for the outlier areas of a sorted series."""
    t = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    a = np.asarray(areas, dtype=float)
    n = len(a)
    outliers = {}

    # Stage 1: blocks of 3 and then 2 dates between two consistent anchors.
    if n >= 6:
        for length in range(MAX_BLOCK, 1, -1):
            for start in range(1, n - length):
                end = start + length - 1
                left, right = start - 1, end + 1
                block = range(start, end + 1)
                if left < 1 or right + 1 >= n or any(k in outliers for k in block):
                    continue
                if (_difference(a[left], a[left - 1]) > SUPPORT or _difference(a[right], a[right + 1]) > SUPPORT
                        or _difference(a[left], a[right]) > SUPPORT):
                    continue
                days = (t[right] - t[left]).days
                if not 0 < days <= MAX_BLOCK_DAYS:
                    continue
                if _change(a[left], a[start]) < JUMP or _change(a[end], a[right]) < JUMP:
                    continue
                expected = np.array([a[left] + (a[right] - a[left]) * (t[k] - t[left]).days / days for k in block])
                deviation = a[start:end + 1] - expected
                with np.errstate(divide="ignore"):
                    pct = np.where(expected == 0, np.inf, np.abs(deviation) / np.abs(expected) * 100)
                if (pct < DEVIATION).any() or not ((deviation < 0).all() or (deviation > 0).all()):
                    continue
                for k in block:
                    outliers[k] = f"block of {length} dates off the trend"

    # Stage 2: jumps between consecutive dates (without the ones already discarded).
    rest = [k for k in range(n) if k not in outliers]
    if len(rest) >= 3:
        for j in range(1, len(rest)):
            prev, curr = rest[j - 1], rest[j]
            jump = _change(a[prev], a[curr])
            if jump < JUMP:
                continue
            prev_supported = j >= 2 and _difference(a[prev], a[rest[j - 2]]) <= SUPPORT
            curr_supported = j + 1 < len(rest) and _difference(a[curr], a[rest[j + 1]]) <= SUPPORT
            if prev_supported != curr_supported:      # the unsupported one is discarded
                k = curr if prev_supported else prev
                outliers.setdefault(k, f"{jump:.0f} % jump not supported by the neighbouring date")
    return outliers


def areas_path(zone):
    return OUTPUT_DIR / zone / f"areas_{zone}.xlsx"


def water_mask_path(zone, date):
    """Sentinel-1 water mask of a date (inside the reservoir outline); used by SWOT."""
    return OUTPUT_DIR / zone / "water_s1" / f"water_{pd.Timestamp(date):%Y-%m-%d}.tif"


def read_areas(zone):
    """Water surface area database of the reservoir (empty if it does not exist yet)."""
    path = areas_path(zone)
    if not path.exists():
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "area_ha": pd.Series(dtype=float),
                             "outlier": pd.Series(dtype=bool)})
    db = pd.read_excel(path)
    db["date"] = pd.to_datetime(db["date"])
    db["outlier"] = db["outlier"].eq(True) if "outlier" in db else False
    return db


def update_areas(zone, new):
    """Add (or replace) dates, flag the outliers again and save the database."""
    db = pd.concat([d for d in (read_areas(zone), new) if not d.empty] or [read_areas(zone)], ignore_index=True)
    db = db.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

    before = set(db.loc[db["outlier"].eq(True), "date"]) if "outlier" in db else set()
    reasons = detect_outliers(db["date"], db["area_ha"])
    db["outlier"] = [i in reasons for i in range(len(db))]
    db["outlier_reason"] = [reasons.get(i, "") for i in range(len(db))]
    for _, row in db[db["outlier"] & ~db["date"].isin(before)].iterrows():
        print(f"  Outlier area: {row['date']:%Y-%m-%d} ({row['area_ha']:.2f} ha), {row['outlier_reason']}")

    path = areas_path(zone)
    path.parent.mkdir(parents=True, exist_ok=True)
    db.assign(date=db["date"].dt.strftime("%Y-%m-%d")).to_excel(path, index=False)
    return db
