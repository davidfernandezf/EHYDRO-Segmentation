# EHYDRO-Segmentation · From water extent to reservoir storage

Code, model and data of the article:

> Fernández-Fernández, D., López-Rebollo, J., Del Pozo, S., Calvo-Montañez, J. A., Peraza Cantrabrana, A. R., González-Aguilera, D. *From water extent to reservoir storage: an automated Sentinel-1 deep learning workflow for reservoir monitoring.*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25236946.svg)](https://doi.org/10.5281/zenodo.25236946)

Code and trained model archived in Zenodo: [doi.org/10.5281/zenodo.25236946](https://doi.org/10.5281/zenodo.25236946).

For any reservoir and period, the tool computes:

1. the reservoir **water surface area** in every **Sentinel-1** radar image (segmented with a deep learning model), and
2. the **relative volume change**, by combining those areas with the **water surface elevation** measured by the **SWOT** satellite.

All the data are downloaded automatically: you only choose the reservoir and the dates.

---

## Contents

1. [What you need](#1-what-you-need)
2. [Step-by-step installation](#2-step-by-step-installation)
3. [First run](#3-first-run)
4. [What each script does](#4-what-each-script-does)
5. [Results of the article](#5-results-of-the-article)
6. [Adding a reservoir](#6-adding-a-reservoir)
7. [Troubleshooting](#7-troubleshooting)
8. [Repository structure](#8-repository-structure)
9. [Article data](#9-article-data)
10. [Citation and licence](#10-citation-and-licence)

---

## 1. What you need

| | |
|---|---|
| **Computer** | Windows, Linux or macOS (13 or later), with about 6 GB of free space for the Python environment and the model. |
| **Graphics card** | **Not required.** With an NVIDIA card the model runs about 10 times faster, but it also works on the processor: a 2048 × 2048 pixel image takes ~1 s on the GPU and ~8 s on the CPU. Downloading is what takes longest. |
| **Internet connection** | The images are downloaded when the scripts run. Each SWOT pass means reading about 400 MB (it is not stored on disk). |
| **Google Earth Engine account** | Free for non-commercial use and research. For the Sentinel-1 images. |
| **NASA Earthdata account** | Free. For the SWOT data (only `run_volume_change.py`). |

---

## 2. Step-by-step installation

This only needs to be done once.

### 2.1. Install conda

If you do not have Anaconda or Miniconda, install [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install). On Windows, then use the **Anaconda Prompt** application to type the commands of this guide; on Linux and macOS, use the terminal.

### 2.2. Download the repository

With git:

```bash
git clone https://github.com/davidfernandezf/EHYDRO-Segmentation.git
cd EHYDRO-Segmentation
```

Or without git: on GitHub, **Code → Download ZIP**, unzip it and move into the folder with `cd` (for example, `cd C:\Users\<user>\Downloads\EHYDRO-Segmentation`).

### 2.3. Create the Python environment

```bash
conda env create -f environment.yml
conda activate satellite-reservoir-monitoring
```

The first command takes several minutes. The second one must be repeated **every time** you open a new terminal to use the tool.

> **GPU.** Nothing needs to be configured. On Windows and Linux the environment installs ONNX Runtime for NVIDIA GPUs with CUDA 12 and cuDNN 9 included; an up-to-date graphics driver is enough. If there is no NVIDIA GPU (or it fails), the model runs on the CPU and the script says so. To check it:
>
> ```bash
> python -c "import onnx_model; onnx_model.load_model()"
> ```
>
> It prints `Model loaded on the GPU.` or `Model loaded on the CPU`.

### 2.4. Download the model

The model (242 MB) is too large for GitHub and is archived in Zenodo ([doi.org/10.5281/zenodo.25236946](https://doi.org/10.5281/zenodo.25236946)). [Download it here](https://zenodo.org/records/25236946/files/deeplabv3plus_efficientnet-b7_focal_dice_loss.onnx?download=1) and save it in the `model/` folder with its original name:

```text
model/deeplabv3plus_efficientnet-b7_focal_dice_loss.onnx
```

### 2.5. Set up Google Earth Engine

1. Sign up for [Earth Engine](https://code.earthengine.google.com/register) with your Google account, choose **non-commercial use** and create (or choose) a **Google Cloud project**. Write down its ID (for example, `my-ee-project`).
2. In the terminal, with the environment activated:

   ```bash
   earthengine authenticate
   earthengine set_project my-ee-project
   ```

   The first command opens the browser to authorise your account. Instead of the second one, you can also write the project in `constants.py` (`GEE_PROJECT = "my-ee-project"`).

### 2.6. Create a NASA Earthdata account

Sign up at [NASA Earthdata](https://urs.earthdata.nasa.gov/users/new). Nothing else is needed: the first time `run_volume_change.py` has to download SWOT data, it asks for the username and password in the terminal and stores them for the next runs.

---

## 3. First run

Both scripts are configured by editing their first lines with any text editor (Notepad, VS Code...):

```python
ZONE = "Peñarroya"            # reservoir: Peñarroya, Orellana, Vallehermoso or Alange
START_DATE = "2026-01-01"     # first date (included)
END_DATE = "2026-06-30"       # last date (included)
```

Then, with the environment activated and inside the repository folder:

```bash
python run_area.py             # water surface area (Sentinel-1)
python run_volume_change.py    # relative volume change (SWOT + Sentinel-1)
```

With the example settings (Peñarroya, first half of 2026), `run_area.py` takes a few minutes and `run_volume_change.py` somewhat longer, because it reads about 24 SWOT passes (about 10 GB of downloads in total).

The results are saved in the `output/<reservoir>/` folder:

| Script | Result |
|---|---|
| `run_area.py` | `area/area_<reservoir>_<start>_<end>.xlsx` and `.png`: water surface area (ha) of each date, with outliers flagged |
| `run_volume_change.py` | `volume/volume_<reservoir>_<start>_<end>.xlsx` and `.png`: SWOT elevation, area, area–elevation curve and relative volume change (hm³) |

**Nothing is downloaded twice.** Each reservoir keeps what has been computed in two databases (`output/<reservoir>/areas_<reservoir>.xlsx` and `swot_<reservoir>.xlsx`). In every run the script checks which dates exist in the period, takes the ones already computed from those databases and only downloads the missing ones. If a period is extended, only the new dates are processed; without a connection, the saved data are used.

> The volume change is **relative** to the first date of the period (which is 0 hm³), not an absolute volume.

### Options

At the beginning of each script:

```python
SAVE_IMAGES = False           # True: also save the Sentinel-1 image and the water mask of each date
SAVE_SWOT_POINTS = False      # True (run_volume_change.py): save the SWOT pixels of each pass (GeoPackage)
SWOT_PIXELS = "s1_water"      # (run_volume_change.py) or "contour" (see Section 4)
```

- `SAVE_IMAGES = True` saves in `output/<reservoir>/<date>/` the water mask (`mosaic_<date>.tif`), the model input image (`input_RGB_<date>.tif`, VV, VH and VV−VH bands) and the metadata. They can be opened in QGIS.
- `SAVE_SWOT_POINTS = True` saves in `output/<reservoir>/swot_points/` the water pixels used for each pass (lon, lat, elevation), 0.5 to 3 MB per pass.

---

## 4. What each script does

### `run_area.py`: water surface area from Sentinel-1

1. Lists, in Google Earth Engine, the Sentinel-1 dates of the period (GRD product, IW mode, VV and VH). On each date it uses the descending pass if it covers the whole reservoir, and otherwise the ascending one.
2. Downloads the images of the dates not yet computed, from Google Earth Engine, at 10 m. The download is done with the [cubo](https://github.com/ESDS-Leipzig/cubo) library, which is installed with the environment (step 2.3): nothing else needs to be done.
3. Applies a 3 × 3 median filter and builds the normalised VV, VH and VV−VH bands.
4. Segments the water with the model (DeepLabV3+ with an EfficientNet-B7 encoder, threshold 0.5).
5. Computes the area inside the reservoir outline (`aois/`) and flags outlier areas (sudden jumps not supported by the neighbouring dates).

### `run_volume_change.py`: relative volume change with SWOT

1. Searches the SWOT passes (L2_HR_PIXC product) of the period and computes, if missing, the Sentinel-1 area and water mask of the date closest to each one (±3 days).
2. Computes the water surface elevation of each SWOT pass (`swot.py`):
   - pixels classified as water, without bad-quality flags;
   - elevation = SWOT height − tides − EGM2008 geoid;
   - values outside the 2–98 percentiles are removed and the median is taken;
   - temporal check: a pass is discarded if it deviates more than 0.5 m from what the neighbouring passes (±30 days) predict, unless another SWOT track on a nearby day confirms that elevation.
3. Fits the area–elevation curve A(h) with polynomials of degree 1, 2 and 3 and chooses the one with the lowest AIC.
4. Computes the volume change with respect to the first date: ΔV = ∫ A(h) dh.

**Which SWOT pixels are used (`SWOT_PIXELS`).**

- `"contour"`: all the water pixels inside the reservoir outline.
- `"s1_water"` (default): only those that fall on the water of the Sentinel-1 mask of the closest date, removing 1 shoreline pixel. When the reservoir is low, the outline includes dry bed that SWOT sometimes classifies as water, which biases the elevation; the mask avoids it. In addition, very dispersed passes (standard deviation > 2 m) are only accepted if they agree (±0.5 m) with the neighbouring reliable passes.

**Vertical datum.** Plots and volumes use elevations above the EGM2008 geoid (the one of SWOT), valid worldwide. `swot_<reservoir>.xlsx` also stores the REDNAP elevation (`elevation_rednap_m`, official heights in Spain) computed with the IGN EGM08-REDNAP geoid (`geoid/`), to compare with official records; outside mainland Spain and the Balearic Islands it is left empty. The volume change is the same with both datums.

---

## 5. Results of the article

**Water segmentation.** The model was evaluated on 12 Sentinel-1 images of four reservoirs in the Guadiana River Basin that were not used for training. Globally: **precision 0.9600, IoU 0.9366 and recall 0.9747**. The reference and predicted masks are in [`article_data/test_scenes/`](article_data/test_scenes/).

**Relative volume change with SWOT.** In Peñarroya (August 2023 – June 2026), 119 SWOT–Sentinel-1 pairs gave a linear curve A = 19.5778·h − 13976.99 (R² = 0.9939, RMSE = 3.94 ha). To repeat it with the tool, in `run_volume_change.py`:

```python
ZONE = "Peñarroya"
START_DATE = "2023-08-01"
END_DATE = "2026-06-30"
SWOT_PIXELS = "contour"
```

---

## 6. Adding a reservoir

1. Draw its outline (for example, in QGIS), slightly larger than the full reservoir, and save it in `aois/` as GeoJSON in EPSG:4326 (geographic coordinates).
2. Add it to `ZONES` in `reservoirs.py`:

   ```python
   "NewReservoir": {
       "df": pd.DataFrame([{"id": 1, "lon": -3.0000, "lat": 39.0000}]),  # centre of the reservoir
       "tile_size": 1024,                                                # side of the box, in 10 m pixels
       "aoi_geojson": AOI_DIR / "new_reservoir.geojson",
   },
   ```

3. Use the same name in `ZONE`.

The download box (`tile_size` × 10 m around the point) must cover the whole reservoir with some margin: 1024 means 10.24 km. The smaller it is, the faster. For very elongated reservoirs, several points can be given in `df`.

---

## 7. Troubleshooting

**`conda` is not recognised as a command.** On Windows, use the *Anaconda Prompt* application instead of the normal terminal.

**`No module named ...`.** The environment is not activated: `conda activate satellite-reservoir-monitoring`.

**`Could not query Google Earth Engine`.** Check the connection and step 2.5 (authentication and project). Without access to Earth Engine, the script continues with the data already saved.

**`Model not found`.** Check step 2.4: the `.onnx` file must be in `model/` with its original name.

**The script asks for a username and password.** They are the NASA Earthdata ones (step 2.6); they are only asked the first time.

**`CERTIFICATE_VERIFY_FAILED`.** An antivirus or your institution's network inspects HTTPS traffic with its own certificate, which Python does not recognise. Try from another network or ask your IT service; do not disable certificate verification.

**`DLL load failed` when importing `rasterio`, `h5py` or `pyexpat` (Windows).** A folder in the Windows `PATH` contains another copy of GDAL (for example, the `Library\bin` folder of another conda environment added by hand), and its libraries are loaded instead of the environment's ones. Remove those folders from the `PATH` (*Edit the system environment variables*) and open a new terminal.

**`CRSError` or `PROJ: ... proj.db` when querying Google Earth Engine.** Some Windows environment variables (`PROJ_LIB`, `PROJ_DATA` or `GDAL_DATA`) point to another GDAL/PROJ installation. Delete them (*Edit the system environment variables*) and open a new terminal.

**It is slow.** The first run on a reservoir downloads the whole period. Try a few months first; later runs only process the new dates.

---

## 8. Repository structure

```text
EHYDRO-Segmentation/
├── run_area.py              # water surface area (Sentinel-1)
├── run_volume_change.py     # SWOT + Sentinel-1 → relative volume change
├── segmentation.py          # Sentinel-1 in Google Earth Engine, model and area
├── swot.py                  # SWOT PIXC: elevation of each pass and quality checks
├── areas.py                 # water surface area database and outlier filter
├── onnx_model.py            # ONNX model loading (GPU if possible)
├── reservoirs.py            # available reservoirs
├── constants.py             # Earth Engine project and paths
├── environment.yml          # conda environment
├── aois/                    # reservoir outlines
├── model/                   # the ONNX model goes here (separate download)
├── geoid/                   # EGM08-REDNAP geoid (IGN) for the REDNAP elevation
├── article_data/            # data of the article (Section 9)
├── training/                # model training notebook (Google Colab)
└── output/                  # created when the scripts run: results and databases
```

**Model.** DeepLabV3+ with an EfficientNet-B7 encoder, trained on the [S1S2-Water](https://doi.org/10.5281/zenodo.8314175) dataset. Three input channels (VV, VH and VV−VH in dB, normalised to [−28, −5], [−32, −5] and [4, 13]) and a water / non-water output. The training notebook is in `training/` (it has its own dependencies, which the notebook installs in Google Colab).

---

## 9. Article data

The `article_data/` folder contains the data used in the article. They are not needed to run the tool.

| File | Content |
|---|---|
| `test_scenes/` | 12 independent Sentinel-1 test scenes (three per reservoir) used to evaluate the model: manually digitised reference mask (`_gt.tif`) and model prediction (`_pred.tif`), 1 = water, 0 = non-water. Details in its [README](article_data/test_scenes/README.md). |
| `model_training_history.csv` | Loss and IoU of the model on the training and validation sets in each epoch (`epoch`, `train_loss`, `train_iou`, `val_loss`, `val_iou`). The model of this repository is the one of epoch 50. |
| `penarroya_sentinel1_water_area.csv` | Water surface area of Peñarroya in each Sentinel-1 image, January 2016 – June 2026 (`date`, `area_m2`, `area_ha`). |
| `penarroya_swot_water_level.csv` | Water surface elevation of Peñarroya in each SWOT pass, August 2023 – June 2026 (`datetime_utc`; `elevation_rednap_m` and `elevation_egm2008_m`, elevation above the REDNAP and EGM2008 datums; `quality_ok`, whether the pass passed the quality check of the article; `file`, SWOT PIXC file). |
| `penarroya_official_records_SIRA.xlsx` | Official daily water level (m a.s.l., REDNAP) and storage volume (hm³) of Peñarroya, from SIRA Guadiana (sheet `Data`). Used to validate the results. |

---

## 10. Citation and licence

If you use this code or these data, please cite the article (see above) and this repository:

> Fernández-Fernández, D., López-Rebollo, J., Del Pozo, S., Calvo-Montañez, J. A., Peraza Cantrabrana, A. R., González-Aguilera, D. (2026). EHYDRO-Segmentation: Sentinel-1 deep learning workflow for reservoir monitoring (code and trained model) (v1.0). Zenodo. https://doi.org/10.5281/zenodo.25236946

Code under the [MIT](LICENSE) licence; data and model under [CC BY 4.0](LICENSE-DATA.md).
