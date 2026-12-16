from osgeo import gdal
import os

import numpy as np

def load_tiff_image(file_path, is_mask=False):
    """Load and normalize a GeoTIFF image or binary mask.

    For Sentinel-1 input images, the first three bands are normalized using
    the ranges applied during model training:
        Band 1 (VV):    [-28, -5] dB
        Band 2 (VH):    [-32, -5] dB
        Band 3 (VV-VH): [4, 13] dB

    Masks are loaded without normalization.
    """
    dataset = gdal.Open(file_path, gdal.GA_ReadOnly)
    if dataset is None:
        print(f"Failed to open {file_path}")
        return None

    bands = dataset.RasterCount
    if bands < 3 and not is_mask:
        print(f"Error: Not enough bands in {file_path}. It has only {bands} band(s).")
        return None

    image = []
    for b in range(1, min(bands, 3) + 1):
        band = dataset.GetRasterBand(b)
        if band is None:
            print(f"Band {b} does not exist in {file_path}")
            continue
        img_array = band.ReadAsArray().astype(np.float32)

        if not is_mask:
            if b == 1:
                img_array = np.clip(img_array, -28, -5)
                min_val, max_val = -28, -5
            elif b == 2:
                img_array = np.clip(img_array, -32, -5)
                min_val, max_val = -32, -5
            elif b == 3:
                img_array = np.clip(img_array, 4, 13)
                min_val, max_val = 4, 13

            img_array = (img_array - min_val) / (max_val - min_val)

        image.append(img_array)

    return np.stack(image, axis=-1) if image else None

def load_tiff_images_from_directory(directory, is_mask=False):
    """Load all GeoTIFF files from a directory in alphabetical order."""
    images = []
    files = sorted([f for f in os.listdir(directory) if f.lower().endswith(".tif")])
    for filename in files:
        file_path = os.path.join(directory, filename)
        image = load_tiff_image(file_path, is_mask=is_mask)
        if image is not None:
            images.append(image)
        else:
            print(f"Failed to load data from {file_path}")
    return np.array(images)

def process_dataset(data_dir):
    """Load train, validation, and test image/mask subsets.

    Expected directory structure:
        data_dir/
            train/image/
            train/mask/
            val/image/
            val/mask/
            test/image/
            test/mask/
    """
    dirs = {'train': ('image', 'mask'),
            'val': ('image', 'mask'),
            'test': ('image', 'mask')}
    data = {}
    for phase, (img_folder, mask_folder) in dirs.items():
        img_dir = os.path.join(data_dir, phase, img_folder)
        mask_dir = os.path.join(data_dir, phase, mask_folder)

        print(f"\n📂 Loading {phase}...")
        images = load_tiff_images_from_directory(img_dir)
        masks = load_tiff_images_from_directory(mask_dir, is_mask=True)

        masks = np.clip(masks, 0, 1).astype(np.float32)

        if len(images) != len(masks):
            print(f"⚠️ Different number of images ({len(images)}) and masks ({len(masks)}) in {phase}!")

        data[phase] = {'images': images, 'masks': masks}
        print(f"✅ {phase}: {len(images)} images and {len(masks)} masks loaded.")
    return data

