# =============================================================================
# BLOCK 2 · RELATIVE VOLUME CHANGE FROM SWOT AND SENTINEL-1
# =============================================================================
#
# Article method (Section 2.3.2):
#   1. Sentinel-1 water surface area and water mask of the date closest to each
#      SWOT pass (at most ±3 days).
#   2. Water surface elevation of each SWOT PIXC pass (swot.py), using the pixels
#      that fall on the water of that mask (SWOT_PIXELS = "s1_water") or inside
#      the whole reservoir outline, as in the article (SWOT_PIXELS = "contour");
#      if there are several passes on the same day, the median is used.
#   3. Area–elevation curve A(h): polynomials of degree 1, 2 and 3; the one with
#      the lowest AIC is chosen.
#   4. Relative volume change with respect to the first date:
#      ΔV(t) = ∫ A(h) dh between h(reference) and h(t).
#
# The data are stored in two databases per reservoir:
#   output/<ZONE>/swot_<ZONE>.xlsx    elevation of each SWOT pass (EGM2008 and REDNAP)
#   output/<ZONE>/areas_<ZONE>.xlsx   water surface area of each Sentinel-1 date
# Each run searches the SWOT passes and Sentinel-1 dates of the period; what is
# already in the databases is taken from them straight away and only what is
# missing is downloaded and processed. Without a connection, only saved data are used.
#
# Options:
#   SAVE_IMAGES = True          also saves the water mask and the Sentinel-1
#                               image of the dates that are computed
#   SAVE_SWOT_POINTS = True     also saves the water pixels of each SWOT pass
#                               in a GeoPackage (output/<ZONE>/swot_points/)
#   SWOT_PIXELS = "contour"     SWOT pixels of the whole outline (article method);
#                               default "s1_water", only those on Sentinel-1 water
#
# Results in output/<ZONE>/volume/ (Excel and plot). The plots use elevations
# above the EGM2008 geoid; the volume change does not depend on the vertical datum.
# =============================================================================

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from areas import areas_path, read_areas, update_areas, water_mask_path
from swot import process_passes, read_swot, search_passes


# -----------------------------------------------------------------------------
# SETTINGS
# -----------------------------------------------------------------------------

ZONE = "Peñarroya"
START_DATE = "2026-01-01"     # both dates included
END_DATE = "2026-06-30"

SAVE_IMAGES = False           # True: also save Sentinel-1 masks and images
SAVE_SWOT_POINTS = False      # True: also save the water pixels of each SWOT pass (GeoPackage)
SWOT_PIXELS = "s1_water"      # "s1_water": SWOT pixels on Sentinel-1 water; "contour": article method

MAX_MATCH_DAYS = 3            # maximum time difference between SWOT and Sentinel-1
POLY_DEGREES = (1, 2, 3)      # candidate degrees of the A(h) curve

out_dir = areas_path(ZONE).parent / "volume"
out_dir.mkdir(parents=True, exist_ok=True)
stem = f"volume_{ZONE}_{START_DATE}_{END_DATE}"


# -----------------------------------------------------------------------------
# 1. SWOT PASSES OF THE PERIOD (search only; they are processed in step 3)
# -----------------------------------------------------------------------------

passes = search_passes(ZONE, START_DATE, END_DATE)          # None if there is no connection
if passes is not None:
    swot_days = passes["datetime"].dt.normalize()
else:
    saved = read_swot(ZONE, START_DATE, END_DATE, SWOT_PIXELS)
    swot_days = saved["datetime"].dt.normalize() if not saved.empty else pd.Series(dtype="datetime64[ns]")


# -----------------------------------------------------------------------------
# 2. SENTINEL-1 AREAS AND MASKS OF THE CLOSEST DATES
# -----------------------------------------------------------------------------

def closest(days, candidates, max_days):
    """For each SWOT day, the closest candidate date (both if tied)."""
    candidates = pd.Series(sorted(set(candidates)))
    chosen = set()
    for d in days:
        diff = (candidates - d).abs().dt.days
        if len(diff) and diff.min() <= max_days:
            chosen.update(candidates[diff == diff.min()])
    return chosen


db = read_areas(ZONE)
margin = pd.Timedelta(days=MAX_MATCH_DAYS)
try:
    from segmentation import segment, sentinel1_dates
    s1 = sentinel1_dates(ZONE, pd.Timestamp(START_DATE) - margin, pd.Timestamp(END_DATE) + margin)
except Exception as exc:
    s1 = None
    print(f"Could not query Google Earth Engine ({type(exc).__name__}: {exc}).\n"
          "Check the connection, that you ran 'earthengine authenticate' and GEE_PROJECT in constants.py.\n"
          "Only the areas already saved are used.")

if s1 is not None:
    valid_db = db.loc[~db["outlier"], "date"]
    needed = closest(pd.to_datetime(swot_days.unique()), pd.concat([s1["date"], valid_db]), MAX_MATCH_DAYS)
    missing = ~s1["date"].isin(db["date"])
    if SWOT_PIXELS == "s1_water":    # dates already computed without a saved water mask
        missing |= s1["date"].map(lambda d: not water_mask_path(ZONE, d).exists())
    if SAVE_IMAGES:
        folder = areas_path(ZONE).parent
        missing |= s1["date"].map(lambda d: not (folder / f"{d:%Y-%m-%d}" / f"mosaic_{d:%Y-%m-%d}.tif").exists())
    new = s1[s1["date"].isin(needed) & missing]
    print(f"Sentinel-1: {len(needed)} dates needed, {len(needed) - len(new)} already computed; "
          f"computing {len(new)}.")
    if len(new):
        db = update_areas(ZONE, segment(ZONE, new, save=SAVE_IMAGES))

areas = db.loc[~db["outlier"], ["date", "area_ha"]].astype({"date": "datetime64[ns]"})


# -----------------------------------------------------------------------------
# 3. SWOT ELEVATIONS (daily median of the valid passes) AND AREA–ELEVATION PAIRS
# -----------------------------------------------------------------------------

masks = None
if SWOT_PIXELS == "s1_water":
    # Mask of the valid Sentinel-1 date closest to each pass (±MAX_MATCH_DAYS).
    with_mask = areas[areas["date"].map(lambda d: water_mask_path(ZONE, d).exists()).astype(bool)].sort_values("date")
    masks = {}
    if passes is not None and not with_mask.empty:
        nearest = pd.merge_asof(
            passes[["file"]].assign(day=passes["datetime"].dt.normalize().astype("datetime64[ns]")).sort_values("day"),
            with_mask[["date"]].astype("datetime64[ns]"), left_on="day", right_on="date", direction="nearest",
            tolerance=pd.Timedelta(days=MAX_MATCH_DAYS)).dropna(subset=["date"])
        masks = {r.file: (r.date, water_mask_path(ZONE, r.date)) for r in nearest.itertuples()}
process_passes(ZONE, passes, masks, save_points=SAVE_SWOT_POINTS)

swot_all = read_swot(ZONE, START_DATE, END_DATE, SWOT_PIXELS)
if swot_all.empty:
    raise SystemExit("There are no valid SWOT passes in that period.")

swot = swot_all.assign(day=swot_all["datetime"].dt.normalize()).groupby("day", as_index=False).agg(
    swot_time=("datetime", "min"), h_m=("elevation_m", "median"))
swot["day"] = swot["day"].astype("datetime64[ns]")

pairs = pd.merge_asof(
    swot.sort_values("day"), areas.sort_values("date"),
    left_on="day", right_on="date", direction="nearest",
    tolerance=pd.Timedelta(days=MAX_MATCH_DAYS),
).dropna(subset=["area_ha"]).rename(columns={"date": "s1_date"})
pairs["delta_days"] = (pairs["s1_date"] - pairs["day"]).dt.days

if len(pairs) < 4:
    raise SystemExit(f"There are only {len(pairs)} SWOT–Sentinel-1 pairs.")


# -----------------------------------------------------------------------------
# 4. AREA–ELEVATION CURVE (degree chosen by AIC)
# -----------------------------------------------------------------------------

h = pairs["h_m"].to_numpy()
a = pairs["area_ha"].to_numpy()
h0 = float(np.round(h.mean()))           # centred for numerical stability

models = []
for deg in POLY_DEGREES:
    if len(pairs) <= deg + 1:
        continue
    coef = np.polyfit(h - h0, a, deg)
    resid = a - np.polyval(coef, h - h0)
    rss = float(np.sum(resid ** 2))
    models.append({
        "degree": deg,
        "centred_coef": coef,
        "AIC": len(a) * np.log(rss / len(a)) + 2 * (deg + 1),
        "R2": 1 - rss / float(np.sum((a - a.mean()) ** 2)),
        "RMSE_ha": float(np.sqrt(np.mean(resid ** 2))),
    })
best = min(models, key=lambda m: m["AIC"])
coef = best["centred_coef"]

# Coefficients in absolute h (to write the equation).
coef_abs = np.poly1d(coef)(np.poly1d([1.0, -h0])).coeffs


# -----------------------------------------------------------------------------
# 5. RELATIVE VOLUME CHANGE
# -----------------------------------------------------------------------------

P = np.polyint(coef)                     # antiderivative of A(h), in ha·m
h_ref = h[0]                             # reference: first date
pairs["dV_hm3"] = (np.polyval(P, h - h0) - np.polyval(P, h_ref - h0)) * 0.01   # 1 ha·m = 0.01 hm³


# -----------------------------------------------------------------------------
# 6. EXCEL FILE AND PLOT
# -----------------------------------------------------------------------------

model_table = pd.DataFrame([
    {"degree": m["degree"], "AIC": m["AIC"], "R2": m["R2"], "RMSE_ha": m["RMSE_ha"],
     "selected": m is best} for m in models
])
equation = " ".join(f"{c:+.10g}·h^{len(coef_abs) - 1 - i}" for i, c in enumerate(coef_abs))

with pd.ExcelWriter(out_dir / f"{stem}.xlsx") as xls:
    pairs.to_excel(xls, sheet_name="Volume_series", index=False)
    model_table.to_excel(xls, sheet_name="A(h)_models", index=False)
    pd.DataFrame({"parameter": ["A(h) equation [ha]", "reference_date", "reference_elevation_m", "vertical_datum",
                                "swot_pixels"],
                  "value": [equation, pairs["day"].iloc[0].date(), h_ref, "EGM2008", SWOT_PIXELS]}).to_excel(
        xls, sheet_name="Equation", index=False)
    swot_all.to_excel(xls, sheet_name="SWOT_passes", index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})

hh = np.linspace(h.min(), h.max(), 200)
ax1.scatter(h, a, s=18, alpha=0.7, label="SWOT–Sentinel-1 pairs")
ax1.plot(hh, np.polyval(coef, hh - h0), lw=1.6, label=f"Degree {best['degree']} polynomial")
ax1.set(xlabel="SWOT water surface elevation (m, EGM2008)", ylabel="Sentinel-1 water surface area (ha)")
ax1.text(0.03, 0.97, f"R² = {best['R2']:.4f}\nRMSE = {best['RMSE_ha']:.2f} ha\nn = {len(pairs)}",
         transform=ax1.transAxes, va="top", fontsize=8)
ax1.legend(loc="lower right", frameon=False, fontsize=8)

ax2.plot(pairs["day"], pairs["h_m"], "-o", ms=3, lw=1.2, label="SWOT water surface elevation")
ax2.set(xlabel="Date", ylabel="SWOT water surface elevation (m, EGM2008)")
ax3 = ax2.twinx()
ax3.plot(pairs["day"], pairs["dV_hm3"], "-s", ms=3, lw=1.2, color="red", label="Relative volume change")
ax3.set_ylabel("Relative volume change (hm³)")
lines = ax2.get_lines() + ax3.get_lines()
ax2.legend(lines, [l.get_label() for l in lines], loc="best", frameon=False, fontsize=8)
for ax in (ax1, ax2):
    ax.grid(axis="y", ls="--", alpha=0.3)
fig.suptitle(f"{ZONE}: {START_DATE} – {END_DATE}")
plt.setp(ax2.get_xticklabels(), rotation=30, ha="right")
fig.tight_layout()
fig.savefig(out_dir / f"{stem}.png", dpi=300)
plt.close(fig)

print(f"\n{ZONE}: {len(swot)} days with SWOT, {len(pairs)} area–elevation pairs.")
print(f"A(h) curve: degree {best['degree']} (R² = {best['R2']:.4f}, RMSE = {best['RMSE_ha']:.2f} ha)")
print(f"ΔV on the last date ({pairs['day'].iloc[-1].date()}): {pairs['dV_hm3'].iloc[-1]:+.2f} hm³")
print(f"Results: {out_dir / stem}.xlsx / .png")
