# =============================================================================
# GENERAL SETTINGS: GOOGLE EARTH ENGINE PROJECT, MODEL AND OUTPUT PATHS
# =============================================================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Google Cloud project registered for Earth Engine (for example, "my-ee-project").
# None: use the account's default project (the one chosen with
# "earthengine set_project" or during authentication).
import os

# Other programs (PostgreSQL/PostGIS, QGIS...) may set these variables for the whole
# computer and make rasterio and pyproj read another GDAL/PROJ installation.
# Removing them here makes each package use its own data.
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)

GEE_PROJECT = None

MODEL_PATH = BASE_DIR / "model" / "deeplabv3plus_efficientnet-b7_focal_dice_loss.onnx"
MODEL_URL = "https://zenodo.org/records/25236946/files/deeplabv3plus_efficientnet-b7_focal_dice_loss.onnx?download=1"

OUTPUT_DIR = BASE_DIR / "output"
