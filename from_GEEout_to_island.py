# Author: Ji Won Suh

import os
import glob
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.io import MemoryFile
from rasterio.enums import Resampling
from rasterio.warp import reproject
import scriptconfig as scfg
from osgeo import gdal

"""
This script merges multiple random forest prediction results generated using
AlphaEarth Foundation features from Google Earth Engine (GEE).

Three GeoTIFF files covering the entire Caribbean are first merged into a
single raster. The merged raster is then clipped and exported at the
individual island level.

The script produces four GeoTIFF files as the final output.
"""

class CarribeanToIslands(scfg.DataConfig):
    """
    ### slurm bash script example ###
    ROOT_PATH=$1 # e.g., root directory where data stored
    INPUT_STEP=$2 # e.g., 'GFW_resCOLD'
    COMPOSITE=$3 # e.g., 'GreedyMaxMin6'
    MIN_CLASS_FRACTION=$4 # e.g., '0.01'

    python3 from_GEEout_to_island.py \
        --rootpath=$ROOT_PATH \
        --input_step=$INPUT_STEP \
        --composite_type=$COMPOSITE \
        --mmu_kernel_size=7 \
        --PDF_flag=True \
        --min_class_fraction=$MIN_CLASS_FRACTION

    """
    rootpath = scfg.Value(None, help='root path for the project')
    input_step = scfg.Value('GFW_TM_COLD', help='input step name')
    composite_type = scfg.Value('NoComposite', help='NoComposite or GreedyMaxMin6')
    mmu_kernel_size = scfg.Value(7, help='mmu_kernel_size, default is 7')
    PDF_flag = scfg.Value(True, help='if True, three classes: PWF (3), PDF (2), nonPF (1)')
    min_class_fraction = scfg.Value(None)


def main(cmdline=1, **kwargs):
    config = CarribeanToIslands.cli(cmdline=cmdline, data=kwargs, strict=True)
    print(config)
        
    # define config variables
    rootpath = config['rootpath']
    input_step = config['input_step']
    composite_type = config['composite_type']
    mmu_kernel_size = config['mmu_kernel_size']
    PDF_flag = config['PDF_flag']
    min_class_fraction = config['min_class_fraction']

    if min_class_fraction is None:
        min_fraction_flag = 0
    else:
        min_fraction_flag = int(min_class_fraction*100)
        
    input_folder = os.path.join(rootpath, "AutomatedPFmapping", composite_type, input_step)
    if 'cstrat' in input_step:
        input_tif_list = [
                        fp for fp in sorted(glob.glob(os.path.join(input_folder, f"Caribbean*minprop{min_fraction_flag}*.tif")))
                        if ("masked" not in os.path.basename(fp)) and ("mosaic" not in os.path.basename(fp))
                    ]
    else:
        input_tif_list = [
                            fp for fp in sorted(glob.glob(os.path.join(input_folder, f"Caribbean*.tif")))
                            if ("masked" not in os.path.basename(fp)) and ("mosaic" not in os.path.basename(fp))
                        ]

    if len(input_tif_list) == 0:
        print(f"No tif found in {input_folder}, fallback to parent folder")

        input_folder = os.path.join(
            rootpath, "AutomatedPFmapping", composite_type, input_step
        )

        input_tif_list = [
            fp for fp in sorted(glob.glob(os.path.join(input_folder, "*2024*.tif")))
            if ("masked" not in os.path.basename(fp)) and ("mosaic" not in os.path.basename(fp))
        ]

    island_mask_dict = {
        "CUBA": os.path.join(rootpath, 'data', 'single_path', 'CUBA_inland_mask.tif'),
        "JAM": os.path.join(rootpath, 'data', 'single_path', 'JAM_inland_mask.tif'),
        "HIS": os.path.join(rootpath, 'data', 'single_path', 'HIS_inland_mask.tif'),
        "PRI": os.path.join(rootpath, 'data', 'single_path', 'PRI_inland_mask.tif'),
    }


    # ------------------------------------------------------------------
    # Mosaic all input tif files
    # ------------------------------------------------------------------
    mosaic_array, mosaic_transform, mosaic_crs = mosaic_input_tifs(input_tif_list)

    # ------------------------------------------------------------------
    # Process each island using its inland mask as reference grid
    # ------------------------------------------------------------------
    for island_name, inland_mask_tif in island_mask_dict.items():
        if 'cstrat' in input_step:
            output_tif = os.path.join(input_folder, f"{island_name}_{input_step}_minprop{min_fraction_flag}_mosaic_mmu{mmu_kernel_size}.tif")
        else:
            output_tif = os.path.join(input_folder, f"{island_name}_{input_step}_mosaic_mmu{mmu_kernel_size}.tif")

        process_one_island(
            mosaic_array=mosaic_array,
            mosaic_transform=mosaic_transform,
            mosaic_crs=mosaic_crs,
            inland_mask_tif=inland_mask_tif,
            output_tif=output_tif,
            PDF_flag=PDF_flag
        )


def mosaic_input_tifs(input_tif_list):
    """
    Mosaic multiple GeoTIFF files into a single in-memory raster.

    Parameters
    ----------
    input_tif_list : list of str
        List of input GeoTIFF paths.

    Returns
    -------
    mosaic_array : np.ndarray
        Mosaic raster array with shape (1, height, width).
    mosaic_transform : Affine
        Transform of the mosaic raster.
    mosaic_crs : CRS
        CRS of the mosaic raster.
    """
    src_files = [rasterio.open(fp) for fp in input_tif_list]

    # Merge all input rasters into one mosaic
    mosaic_array, mosaic_transform = merge(src_files, method="first")

    # Assume all input files share the same CRS
    mosaic_crs = src_files[0].crs

    # Close source files
    for src in src_files:
        src.close()

    return mosaic_array, mosaic_transform, mosaic_crs


def process_one_island(
    mosaic_array,
    mosaic_transform,
    mosaic_crs,
    inland_mask_tif,
    output_tif,
    PDF_flag
):
    """
    Reproject mosaic raster to the inland mask grid and apply mask logic.

    Logic
    -----
    - Where inland mask == 0 -> output = 0
    - Where inland mask == 1 and mosaic value == 1 (nonPF) -> output = 1
    - Where inland mask == 1 and mosaic value == 2 (PF) -> output = 2
    - Otherwise -> output = 0

    Parameters
    ----------
    mosaic_array : np.ndarray
        Mosaic raster array with shape (1, H, W).
    mosaic_transform : Affine
        Transform of mosaic raster.
    mosaic_crs : CRS
        CRS of mosaic raster.
    inland_mask_tif : str
        Path to inland mask GeoTIFF.
    output_tif : str
        Path to output GeoTIFF.
    """
    with rasterio.open(inland_mask_tif) as mask_src:
        mask_arr = mask_src.read(1)
        dst_transform = mask_src.transform
        dst_crs = mask_src.crs
        dst_height = mask_src.height
        dst_width = mask_src.width
        dst_profile = mask_src.profile.copy()
        
    # Prepare destination array on the exact inland mask grid
    reprojected_arr = np.zeros((dst_height, dst_width), dtype=np.uint8)

    # Reproject mosaic raster to match inland mask raster
    reproject(
        source=mosaic_array[0],
        destination=reprojected_arr,
        src_transform=mosaic_transform,
        src_crs=mosaic_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest
    )

    # Convert to integer type after nearest-neighbor reprojection
    reprojected_arr = reprojected_arr.astype(np.uint8)
    unique_vals = np.unique(reprojected_arr)

    # Initialize output with zeros
    out_arr = np.zeros((dst_height, dst_width), dtype=np.uint8)

    # Apply inland mask condition
    inland = (mask_arr == 1)

    # Keep class 1 and 2 only inside inland area
    out_arr[inland & (reprojected_arr == 1)] = 1
    out_arr[inland & (reprojected_arr == 2)] = 2

    if PDF_flag:
        out_arr[inland & (reprojected_arr == 3)] = 3
        output_tif = output_tif.replace('_mosaic', '_3class_mosaic')
    else:
        out_arr[inland & (reprojected_arr == 3)] = 2
    out_arr[~inland] = 0
    
    # Update output profile
    dst_profile.update(
        dtype=rasterio.uint8,
        count=1,
        compress="lzw",
        nodata=0
    )

    # Save output GeoTIFF
    with rasterio.open(output_tif, "w", **dst_profile) as dst:
        dst.write(out_arr, 1)
        
    add_pyramids_color(output_tif, PDF_flag, list_overview=None)
    
    print(f"Saved: {output_tif}")


def add_pyramids_color(filename_tif, PDW_flag, list_overview=None):
    """
        add pyramids and color table in the tif file
    """

    if list_overview is None:
        list_overview = [2, 4, 8, 16, 32, 64]

    if PDW_flag:
        colors =  np.array([np.array([255, 255, 255, 255]),    # Ocean
                       np.array([179, 175, 164, 255]),    # Barren                  
                       np.array([29, 101, 51, 255]),      # Primary wet forest
                       np.array([104, 171, 95, 255]),      # Primary dry forest
                       ])
    else:
        colors = np.array([np.array([255, 255, 255, 255]),    # Ocean
                        np.array([179, 175, 164, 255]),    # Barren                  
                        np.array([29, 101, 51, 255]),      # Primary wet forest
                        ])

    dataset = gdal.Open(filename_tif, gdal.GA_Update)

    # Generate overviews/pyramids
    # The list [2, 4, 8, 16, 32] defines the downsampling factors for the overviews
    dataset.BuildOverviews(overviewlist=list_overview)

    # Get the first band of the image
    band = dataset.GetRasterBand(1)

    # Create a new color table
    color_table = gdal.ColorTable()

    # Set the color for each value in the color table
    for i in range(0, len(colors)):
        color = tuple(colors[i])
        color_table.SetColorEntry(i, color)

    # Assign the color table to the band
    band.SetRasterColorTable(color_table)

    # Save the changes and close the dataset
    dataset = None

    return None


if __name__ == "__main__":
    main()