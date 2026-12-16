# =============================================================================
# BLOCK 1 · RESERVOIR WATER SURFACE AREA FROM SENTINEL-1
# =============================================================================
#
# Water surface area (ha) of each Sentinel-1 date of the period:
#   1. The Sentinel-1 dates of the period are queried in Google Earth Engine.
#      Those already in the reservoir database (output/<ZONE>/areas_<ZONE>.xlsx)
#      are taken from it straight away.
#   2. Only the missing ones are downloaded, segmented with the model and added
#      to the database, flagging the outlier areas.
#   3. An Excel file and a plot of the period are saved in output/<ZONE>/area/.
#
# If Google Earth Engine cannot be reached (no connection or no account), only
# the areas already saved are used.
#
# SAVE_IMAGES = True also saves, for each date, the water mask and the
# Sentinel-1 image in output/<ZONE>/<date>/
# =============================================================================

import matplotlib.pyplot as plt

from areas import areas_path, read_areas, update_areas

ZONE = "Peñarroya"            # reservoir name in reservoirs.py
START_DATE = "2026-01-01"     # both dates included
END_DATE = "2026-06-30"

SAVE_IMAGES = False           # True: also save masks and images (more disk space)

folder = areas_path(ZONE).parent


# 1. Dates missing from the database (or without images, if requested)
db = read_areas(ZONE)
try:
    from segmentation import segment, sentinel1_dates
    dates = sentinel1_dates(ZONE, START_DATE, END_DATE)
except Exception as exc:
    dates = None
    print(f"Could not query Google Earth Engine ({type(exc).__name__}: {exc}).\n"
          "Check the connection, that you ran 'earthengine authenticate' and GEE_PROJECT in constants.py.\n"
          "Only the areas already saved are used.")

if dates is not None:
    missing = ~dates["date"].isin(db["date"])
    if SAVE_IMAGES:
        no_image = dates["date"].map(lambda d: not (folder / f"{d:%Y-%m-%d}" / f"mosaic_{d:%Y-%m-%d}.tif").exists())
        missing = missing | no_image
    print(f"{(~missing).sum()} dates already computed; computing {missing.sum()}.")

    # 2. Water surface area of the missing dates
    if missing.any():
        db = update_areas(ZONE, segment(ZONE, dates[missing], save=SAVE_IMAGES))


# 3. Excel file and plot of the period
q = db[(db["date"] >= START_DATE) & (db["date"] <= END_DATE)]
if q.empty:
    raise SystemExit("There are no water surface areas in that period.")
ok, bad = q[~q["outlier"]], q[q["outlier"]]

out = folder / "area" / f"area_{ZONE}_{START_DATE}_{END_DATE}"
out.parent.mkdir(parents=True, exist_ok=True)
q.assign(date=q["date"].dt.strftime("%Y-%m-%d")).to_excel(f"{out}.xlsx", index=False)

fig, ax = plt.subplots(figsize=(7.5, 3.5))
ax.plot(ok["date"], ok["area_ha"], "-o", ms=3, lw=1, color="#1f77b4", label="Sentinel-1 water surface area")
if not bad.empty:
    ax.plot(bad["date"], bad["area_ha"], "x", ms=6, color="#d62728", label="Outlier (discarded)")
ax.set(xlabel="Date", ylabel="Water surface area (ha)", title=f"{ZONE}: {START_DATE} – {END_DATE}")
ax.grid(axis="y", ls="--", alpha=0.3)
ax.legend(frameon=False)
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(f"{out}.png", dpi=300)
plt.close(fig)

print(f"\n{ZONE}: {len(q)} dates in the period ({len(bad)} outliers).")
print(f"Results: {out}.xlsx / .png")
if SAVE_IMAGES:
    print(f"Images: {folder}/<date>/")
