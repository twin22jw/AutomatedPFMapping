# Author: Ji Won Suh

import scriptconfig as scfg
import numpy as np
import os
import rasterio
from rasterio.transform import xy
import geopandas as gpd
from shapely.geometry import Point

"""
This script generates samples (default 30,000) for training primary forest (PF) and
non-primary forest (non-PF) random forest classification models.

Samples are extracted using either equal allocation (`cequal`), with 50%
assigned to each class, or stratified sampling (`cstrat`) based on class
area. Because primary forest represents a very small proportion of the
total area across the Caribbean islands, `min_class_fraction` can be used
to preserve a minimum class proportion (e.g., 0.01 (1%)), particularly
for stratified sampling.

"""

class GenSample(scfg.DataConfig):
    """
    The docstring will be the description in the CLI help
    """
    rootpath = scfg.Value(None, help='root path')
    out_step = scfg.Value('GFW_COLD_cequal', help='out step name: GFW_resCOLD_cequal, GFW_resCOLD_cequal_AEF_resCOLD_cstrat, GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat')
    output_mode = scfg.Value('tif', help='output mode: "shp" or "tif"')
    composite_type = scfg.Value('NoComposite', help='NoComposite, GreedyMaxMin6, GreedyMaxMin12')
    resilientPF = scfg.Value(True, help='whether to apply resilient PF filtering, default True')
    mmu_kernel_size = scfg.Value(7, help='mmu_kernel_size, default is 7')
    PDF_flag = scfg.Value(True, help='if primary dry forest (PDF) is considered, then True: default True')
    min_class_fraction = scfg.Value(None, help='min_class_fraction for PF class, e.g., 0.01 (1%)')
    min_apply_threshold = scfg.Value(0.0001)
    
    """
    ### slurm bash script example ###
    ROOT_PATH=$1 # e.g., root directory where data stored
    OUT_STEP=$2 # e.g., 'GFW_resCOLD_cequal' (initial), 'GFW_resCOLD_cequal_AEF_resCOLD_cstrat' (1st iteration), 'GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat' (2nd iteration)
    COMPOSITE=$3 # e.g., 'NoComposite', 'GreedyMaxMin6', 'GreedyMaxMin12'
    MIN_FRACTION=$4 e.g., 'None', '0.01', 0.02', '0.03', etc.

    python3 generating_samples.py \
        --rootpath=$ROOT_PATH \
        --out_step=$OUT_STEP \
        --output_mode='shp' \
        --composite_type=$COMPOSITE \
        --resilientPF=True \
        --mmu_kernel_size=7 \
        --PDF_flag=True \
        --min_class_fraction=$MIN_FRACTION
        
    # If you want to use training sample for 1980 TM classification, then use 'output_mode' as 'tif'.
    # If you want to use training sample for AEF classification, then use 'output_mode' as 'shp'.
    """

def main(cmdline=1, **kwargs):
    config = GenSample.cli(cmdline=cmdline, data=kwargs, strict=True)
    print(config)
        
    # define config variables
    rootpath = config['rootpath']
    out_step = config['out_step']
    output_mode = config['output_mode'] 
    composite_type = config['composite_type']
    resilientPF = config['resilientPF']
    mmu_kernel_size = config['mmu_kernel_size']
    PDF_flag = config['PDF_flag']
    min_class_fraction = config['min_class_fraction']
    min_apply_threshold = config['min_apply_threshold']
    
    if not 'resCOLD' in out_step and (resilientPF == True):
        if 'COLD' in out_step:
            out_step = out_step.replace('COLD', 'resCOLD')

    input_step, sampling_flag = parse_step(out_step)    

    # define land mask to consider only inland area
    regions = ["CUBA", "PRI", "HIS", "JAM"]
    land_mask_dict = {
        "CUBA": os.path.join(rootpath, 'data', 'single_path', 'CUBA_inland_mask.tif'),
        "JAM": os.path.join(rootpath, 'data', 'single_path', 'JAM_inland_mask.tif'),
        "HIS": os.path.join(rootpath, 'data', 'single_path', 'HIS_inland_mask.tif'),
        "PRI": os.path.join(rootpath, 'data', 'single_path', 'PRI_inland_mask.tif'),
    }

    out_folder = os.path.join(rootpath, "AutomatedPFmapping", composite_type, input_step, "samples")
    os.makedirs(out_folder, exist_ok=True)
    if PDF_flag:
        # this is multiclass version which includes non-primary forest, primary wet forest, and primary dry forest
        generate_samples_multiclass(
            rootpath=rootpath,
            out_step=out_step,
            composite_type=composite_type,
            regions=regions,
            land_mask_dict=land_mask_dict,
            total_samples=30000,
            output_mode=output_mode,
            out_folder=out_folder,
            mmu_kernel_size=mmu_kernel_size,
            min_class_fraction=min_class_fraction,
            min_apply_threshold=min_apply_threshold,
            PDF_flag=PDF_flag
            )
    else:
        # this is binary version which includes non-primary forest, primary forest
        generate_samples(
            rootpath=rootpath,
            out_step=out_step,
            composite_type=composite_type,
            regions=regions,
            land_mask_dict=land_mask_dict,
            total_samples=30000,
            output_mode=output_mode,
            out_folder=out_folder,
            mmu_kernel_size=mmu_kernel_size
        )


def parse_step(out_step):
    """
    possible out_step:
    1) GFW_resCOLD_cequal (for initial training sample)
    2) GFW_resCOLD_cequal_AEF_resCOLD_cstrat (for 1st iteration of stratified random sample)
    3) GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat (for 2nd iteration of stratified random rample)
    """
    parts = out_step.split("_")

    # case 1: TM exists and last token is TM 
    # NOTE: back up for 1980's TM classification sampling
    if "TM" in parts and parts[-1] == "TM":
        sampling_flag = parts[-2]
        input_parts = parts[:-2]

    # case 2: TM exists but not at the end → treat as normal
    # NOTE: back up for 1980's TM classification sampling
    elif "TM" in parts:
        sampling_flag = parts[-1]
        input_parts = parts[:-1]

    # case 3: no TM
    else:
        sampling_flag = parts[-1]
        input_parts = parts[:-1]

    input_step = "_".join(input_parts)

    return input_step, sampling_flag

    
def allocate_even_counts(raw_counts, total_target):
    """
    Allocate sample counts while keeping even numbers.

    This is useful when each region needs an even number of samples
    so that PF and Other can be split 50:50.
    This is for binary class case (non-primary forest & primary forest)
    """
    even_counts = np.array([int(2 * round(v / 2.0)) for v in raw_counts], dtype=int)
    diff = int(total_target - even_counts.sum())

    if diff != 0:
        residuals = raw_counts - even_counts
        order = np.argsort(np.abs(residuals))[::-1]
        step = 2 if diff > 0 else -2
        remaining = abs(diff)

        for idx in order:
            if remaining <= 0:
                break
            if step < 0 and even_counts[idx] <= 2:
                continue
            even_counts[idx] += step
            remaining -= 2

    return even_counts


def allocate_stratified_counts(raw_counts, total_target):
    """
    Allocate integer sample counts while preserving the total sum.

    This function is suitable for general proportional allocation,
    unlike allocate_even_counts() which forces even numbers.

    Parameters
    ----------
    raw_counts : array-like
        Floating-point target counts.
    total_target : int
        Desired total integer count.

    Returns
    -------
    np.ndarray
        Integer counts summing to total_target.
    """
    raw_counts = np.asarray(raw_counts, dtype=float)

    base_counts = np.floor(raw_counts).astype(int)
    remainder = int(total_target - base_counts.sum())

    if remainder > 0:
        fractional = raw_counts - base_counts
        order = np.argsort(fractional)[::-1]
        for idx in order[:remainder]:
            base_counts[idx] += 1

    elif remainder < 0:
        fractional = raw_counts - base_counts
        order = np.argsort(fractional)
        for idx in order[:abs(remainder)]:
            if base_counts[idx] > 0:
                base_counts[idx] -= 1

    return base_counts


def save_samples_as_shapefile(out_step, sample_records, crs, out_folder, mmu_kernel_size, composite_type, PDF_flag, min_class_fraction):
    """
    Save sampled points as a shapefile.
    """
    if composite_type == 'GreedyMaxMin6':
        composite_flag = 'GMM6' # reduce the length of filename
    elif composite_type == 'GreedyMaxMin12':
        composite_flag = 'GMM12' # reduce the length of filename
    else:
        composite_flag = 'NC' # 'NoComposite'
    if PDF_flag:
        out_shp = os.path.join(out_folder, f"{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{int(min_class_fraction*100)}.shp")
    else:
        out_shp = os.path.join(out_folder, f"{out_step}_mmu{mmu_kernel_size}_{composite_flag}.shp")
    gdf = gpd.GeoDataFrame(sample_records, crs=crs)
    gdf.to_file(out_shp)
    print(f"Saved shapefile: {out_shp}")


def save_samples_as_tif(out_step, sample_rows_cols_dict, ref_info_dict, out_dir, mmu_kernel_size, composite_type):
    """
    Save sampled points as per-island TIFFs.

    Output coding
    -------------
    0 = no sample
    1 = Other sample
    2 = PF sample 
    3 = PF sample (if applicable, primary dry forest)
    """
    if composite_type == 'GreedyMaxMin6':
        composite_flag = 'GMM6'
    elif composite_type == 'GreedyMaxMin12':
        composite_flag = 'GMM12'
    else:
        composite_flag = 'NC'
    os.makedirs(out_dir, exist_ok=True)
        
    for region, sample_info in sample_rows_cols_dict.items():
        arr_shape = ref_info_dict[region]["shape"]
        profile = ref_info_dict[region]["profile"].copy()

        out_arr = np.zeros(arr_shape, dtype=np.uint8)

        pf_rows = sample_info["pf_rows"]
        pf_cols = sample_info["pf_cols"]
        other_rows = sample_info["other_rows"]
        other_cols = sample_info["other_cols"]

        out_arr[other_rows, other_cols] = 1
        out_arr[pf_rows, pf_cols] = 2

        profile.update(
            dtype=rasterio.uint8,
            count=1,
            nodata=0,
            compress="lzw"
        )

        out_tif = os.path.join(out_dir, f"{region}_{out_step}_mmu{mmu_kernel_size}_{composite_flag}.tif")
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(out_arr, 1)

        print(f"Saved tif: {out_tif}")


def save_samples_as_tif_multiclass(
    out_step, sample_rows_cols_dict, ref_info_dict, out_dir, mmu_kernel_size, composite_type, min_class_fraction):
    """
    Save sampled points as per-island TIFFs.

    Output coding
    -------------
    0 = no sample
    1 = Other sample
    2 = Wet PF sample
    3 = Dry PF sample
    """
    if composite_type == 'GreedyMaxMin6':
        composite_flag = 'GMM6'
    elif composite_type == 'GreedyMaxMin12':
        composite_flag = 'GMM12'
    else:
        composite_flag = 'NC'
    os.makedirs(out_dir, exist_ok=True)
    for region, sample_info in sample_rows_cols_dict.items():
        arr_shape = ref_info_dict[region]["shape"]
        profile = ref_info_dict[region]["profile"].copy()
        out_arr = np.zeros(arr_shape, dtype=np.uint8)

        wetpf_rows = sample_info[2]["rows"]
        wetpf_cols = sample_info[2]["cols"]
        drypf_rows = sample_info[3]['rows']
        drypf_cols = sample_info[3]["cols"]
        other_rows = sample_info[1]["rows"]
        other_cols = sample_info[1]["cols"]

        out_arr[other_rows, other_cols] = 1
        out_arr[wetpf_rows, wetpf_cols] = 2
        out_arr[drypf_rows, drypf_cols] = 3
        
        profile.update(
            dtype=rasterio.uint8,
            count=1,
            nodata=0,
            compress="lzw"
        )

        out_tif = os.path.join(out_dir, f"{region}_{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{int(min_class_fraction*100)}.tif")
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(out_arr, 1)

        print(f"Saved tif: {out_tif}")
        

def generate_samples_multiclass(
    rootpath,
    composite_type,
    out_step,
    regions,
    land_mask_dict,
    total_samples=30000,
    samples_per_island=None,
    seed=2025,
    output_mode="shp",
    out_folder=None,
    mmu_kernel_size=7,
    min_class_fraction=0.03,
    min_apply_threshold=0.0001, # if minimum class is less than 0.1%, no apply min_class_fraction
    PDF_flag=True,
    
):
    """
    Generate stratified random samples for multiple classes.

    Sampling logic
    --------------
    1. Allocate total samples to each island based on sampling_flag.
    2. Within each island, allocate samples across classes using class area fractions.
    3. If a class fraction is smaller than min_class_fraction, force it to min_class_fraction.
    4. Renormalize fractions so total remains 1.
    5. Randomly sample pixels from each class without replacement.

    Parameters
    ----------
    rootpath : str
        Root project directory.
    composite_type : str
        Composite type folder name.
    out_step : str
        Output step string that will be parsed by parse_step().
    regions : list of str
        Island names, e.g. ["CUBA", "HIS", "JAM", "PRI"].
    land_mask_dict : dict
        Dictionary of land mask tif paths for each island.
    class_values : list of int
        Target class values to sample, e.g. [1, 2, 3].
    total_samples : int, default=30000
        Total number of samples for Caribbean-wide strategies.
    samples_per_island : int or None, default=None
        Number of samples per island for iequal strategy.
    seed : int, default=2025
        Random seed.
    output_mode : str, default="shp"
        "shp" or "tif".
    out_folder : str or None, default=None
        Output folder.
    mmu_kernel_size : int, default=7
        MMU kernel size used in mosaic file naming.
    min_class_fraction : float, default=0.03
        Minimum within-island class fraction for stratified allocation.

    Returns
    -------
    sample_records : list of dict
        Point records for shapefile output.
    sample_rows_cols_dict : dict
        Sampled row/col indices by region and class.
    """
    rng = np.random.default_rng(seed)

    # --------------------------------------------------
    # 1. Read rasters and land masks
    # --------------------------------------------------
    island_info = {}
    ref_info_dict = {}

    input_step, sampling_flag = parse_step(out_step)
    print("input_step:", input_step, "sampling_flag:", sampling_flag)
    
    class_values = [1,2,3]
    
    for region in regions:
        if PDF_flag:
            if sampling_flag == 'cstrat':
                raster_path = os.path.join(rootpath,
                                        "AutomatedPFmapping",
                                        composite_type,
                                        input_step,
                                        f"{region}_{input_step}_minprop{int(min_class_fraction*100)}_3class_mosaic_mmu{mmu_kernel_size}.tif")
                if not os.path.exists(raster_path):
                    raster_path = os.path.join(rootpath,
                                            "AutomatedPFmapping",
                                            composite_type,
                                            input_step,
                                            f"{region}_{input_step}_3class_mosaic_mmu{mmu_kernel_size}.tif")

            else: 
                raster_path = os.path.join(rootpath,
                                           "AutomatedPFmapping",
                                           composite_type,
                                           input_step,
                                           f"{region}_{input_step}_3class_mosaic_mmu{mmu_kernel_size}.tif")
        else:
            raster_path = os.path.join(
                rootpath,
                "AutomatedPFmapping",
                composite_type,
                input_step,
                f"{region}_{input_step}_mosaic_mmu{mmu_kernel_size}.tif"
            )
        if not os.path.exists(raster_path):
            raise FileNotFoundError(f"No tif found: {raster_path}")

        mask_path = land_mask_dict[region]

        with rasterio.open(raster_path) as src:
            arr = src.read(1)
            profile = src.profile.copy()
            transform = src.transform
            crs = src.crs
            nodata = src.nodata

        with rasterio.open(mask_path) as msk:
            land_mask = msk.read(1)

        if arr.shape != land_mask.shape:
            raise ValueError(
                f"Shape mismatch for {region}: raster {arr.shape}, mask {land_mask.shape}"
            )

        # Valid land pixels only
        valid_mask = (land_mask == 1)
        if nodata is not None:
            valid_mask &= (arr != nodata)

        # Store row/col indices for each target class
        class_indices = {}
        class_counts = {}

        for cls in class_values:
            cls_mask = (arr == cls) & valid_mask
            cls_rows, cls_cols = np.where(cls_mask)
            class_indices[cls] = {
                "rows": cls_rows,
                "cols": cls_cols,
            }
            class_counts[cls] = len(cls_rows)

        island_info[region] = {
            "arr": arr,
            "valid_mask": valid_mask,
            "n_valid": int(valid_mask.sum()),
            "class_indices": class_indices,
            "class_counts": class_counts,
            "transform": transform,
            "crs": crs,
        }

        ref_info_dict[region] = {
            "shape": arr.shape,
            "profile": profile,
        }

        class_msg = ", ".join(
            [f"class {cls}={class_counts[cls]}" for cls in class_values]
        )
        print(f"{region}: valid={island_info[region]['n_valid']}, {class_msg}")

    # --------------------------------------------------
    # 2. Decide total samples per island based on entire Caribbean
    # --------------------------------------------------
    if sampling_flag == "cstrat":
        total_valid = sum(island_info[r]["n_valid"] for r in regions)
        fractions = np.array(
            [island_info[r]["n_valid"] / total_valid for r in regions],
            dtype=float
        )
        raw_totals = fractions * total_samples
        region_totals = allocate_stratified_counts(raw_totals, total_samples)
        samples_per_region = {r: int(n) for r, n in zip(regions, region_totals)}

    elif sampling_flag == "cequal":
        total_valid = sum(island_info[r]["n_valid"] for r in regions)
        fractions = np.array(
            [island_info[r]["n_valid"] / total_valid for r in regions],
            dtype=float
        )
        raw_totals = fractions * total_samples
        region_totals = allocate_even_counts(raw_totals, total_samples)
        samples_per_region = {r: int(n) for r, n in zip(regions, region_totals)}

    elif sampling_flag == "iequal":
        if samples_per_island is None:
            raise ValueError("samples_per_island must be provided for 'iequal'")
        samples_per_region = {r: int(samples_per_island) for r in regions}

    else:
        raise ValueError(f"Unknown sampling_flag: {sampling_flag}")

    print("Samples per region:", samples_per_region)

    # --------------------------------------------------
    # 3. Sample each island
    # --------------------------------------------------
    sample_records = []
    sample_rows_cols_dict = {}
    feature_id = 0

    for region in regions:
        info = island_info[region]
        transform = info["transform"]
        n_total = samples_per_region[region]

        # cstrat: class-wise area-proportional within island + 3% minimum rule
        # cequal / iequal: keep equal allocation across classes
        if sampling_flag == "cstrat":
            n_targets = allocate_class_counts_with_min_fraction(
                class_counts_dict=info["class_counts"],
                n_total=n_total,
                min_fraction=min_class_fraction,
                min_apply_threshold=min_apply_threshold
            )

        elif sampling_flag in ["cequal", "iequal"]:
            present_classes = [cls for cls in class_values if info["class_counts"][cls] > 0]
            n_present = len(present_classes)

            n_targets = {cls: 0 for cls in class_values}
            if n_present > 0 and n_total > 0:
                base = n_total // n_present
                rem = n_total - (base * n_present)

                for cls in present_classes:
                    n_targets[cls] = base

                # Distribute remainder
                for i, cls in enumerate(present_classes[:rem]):
                    n_targets[cls] += 1

        else:
            raise ValueError(f"Unsupported sampling_flag: {sampling_flag}")

        sample_rows_cols_dict[region] = {}

        print(f"\n{region} target allocation:")
        for cls in class_values:
            print(
                f"  class {cls}: available={info['class_counts'][cls]}, "
                f"target={n_targets[cls]}"
            )

        for cls in class_values:
            rows = info["class_indices"][cls]["rows"]
            cols = info["class_indices"][cls]["cols"]
            n_available = info["class_counts"][cls]
            n_target = n_targets[cls]
            n_sample = min(n_target, n_available)

            if n_sample < n_target:
                print(
                    f"Warning: {region} class {cls} shortage "
                    f"({n_sample} < {n_target})"
                )

            if n_sample > 0:
                idx = rng.choice(n_available, size=n_sample, replace=False)
                rows_s = rows[idx]
                cols_s = cols[idx]
            else:
                rows_s = np.array([], dtype=int)
                cols_s = np.array([], dtype=int)

            sample_rows_cols_dict[region][cls] = {
                "rows": rows_s,
                "cols": cols_s,
            }

            # Build point records
            for r, c in zip(rows_s, cols_s):
                x, y = xy(transform, r, c, offset="center")
                sample_records.append(
                    {
                        "region": region,
                        "class": int(cls),
                        "row": int(r),
                        "col": int(c),
                        "id": int(feature_id),
                        "geometry": Point(x, y),
                    }
                )
                feature_id += 1

    # --------------------------------------------------
    # 4. Print summary
    # --------------------------------------------------
    print("\nFinal sampled counts by region:")
    for region in regions:
        msg = []
        total_region = 0
        for cls in class_values:
            n_cls = len(sample_rows_cols_dict[region][cls]["rows"])
            total_region += n_cls
            msg.append(f"class {cls}={n_cls}")
        print(f"{region}: {', '.join(msg)}, Total={total_region}")

    # --------------------------------------------------
    # 5. Save output
    # --------------------------------------------------
    if output_mode == "shp":
        first_crs = island_info[regions[0]]["crs"]
        save_samples_as_shapefile(
            out_step,
            sample_records,
            first_crs,
            out_folder,
            mmu_kernel_size,
            composite_type,
            PDF_flag,
            min_class_fraction
        )

    elif output_mode == "tif":
        if PDF_flag:
            save_samples_as_tif_multiclass(
                out_step,
                sample_rows_cols_dict,
                ref_info_dict,
                out_folder,
                mmu_kernel_size,
                composite_type,
                min_class_fraction
            )

    else:
        raise ValueError("output_mode must be either 'shp' or 'tif'")

    return sample_records, sample_rows_cols_dict


def generate_samples(
    rootpath,
    composite_type,
    out_step,
    regions,
    land_mask_dict,
    total_samples=30000,
    samples_per_island=None,
    pf_value=2,
    other_value=1,
    seed=2025,
    output_mode="shp",
    out_folder=None,
    mmu_kernel_size=7
):
    """
    Generate PF / Other samples under different sampling strategies.

    Parameters
    ----------
    rootpath : str
        Root project directory.
    input_step : str
        Subfolder name containing mosaic rasters.
    regions : list of str
        Island names, e.g. ["CUBA", "PRI", "HIS", "JAM"].
    land_mask_dict : dict
        Dictionary of land mask tif paths for each island.
        Example:
            {
                "CUBA": "/path/to/CUBA_land_mask.tif",
                ...
            }
    sampling_flag : str
        Sampling strategy.
        Options:
            - "cstrat": caribbean stratified
            - "cequal": area allocation based on the area of island, then equal sampling 50% vs 50%
            - "iequal": each island has been allocated same, then equal sampling 50% vs 50%
    total_samples : int
        Total number of samples for Caribbean-wide strategies.
    samples_per_island : int or None
        Number of samples for each island when sampling_method="island_50_50".
    pf_value : int
        Raster value for PF.
    other_value : int
        Raster value for Other.
    seed : int
        Random seed.
    output_mode : str
        "shapefile" or "tif"
    out_path : str
        Output shapefile path or output directory for tif mode.
    """
    rng = np.random.default_rng(seed)

    # --------------------------------------------------
    # 1. Read rasters and land masks
    # --------------------------------------------------
    island_info = {}
    ref_info_dict = {}

    input_step, sampling_flag = parse_step(out_step)
    
    for region in regions:
        if 'cstrat' in sampling_flag:
            raster_path = os.path.join(
                rootpath, "AutomatedPFmapping", composite_type, input_step, f"{region}_{input_step}_3class_mosaic_mmu{mmu_kernel_size}.tif"
            )
        else:
            raster_path = os.path.join(
                rootpath, "AutomatedPFmapping", composite_type, input_step, f"{region}_{input_step}_mosaic_mmu{mmu_kernel_size}.tif"
            )
        if not os.path.exists(raster_path):
            print(f'no tif in {raster_path}')
            return
        
        mask_path = land_mask_dict[region]

        with rasterio.open(raster_path) as src:
            arr = src.read(1)
            profile = src.profile.copy()
            transform = src.transform
            crs = src.crs
            nodata = src.nodata

        with rasterio.open(mask_path) as msk:
            land_mask = msk.read(1)

        if arr.shape != land_mask.shape:
            raise ValueError(f"Shape mismatch for {region}: raster {arr.shape}, mask {land_mask.shape}")

        valid_mask = (land_mask == 1)
        if nodata is not None:
            valid_mask &= (arr != nodata)

        pf_mask = (arr == pf_value) & valid_mask
        other_mask = (arr == other_value) & valid_mask

        pf_rows, pf_cols = np.where(pf_mask)
        other_rows, other_cols = np.where(other_mask)

        island_info[region] = {
            "arr": arr,
            "valid_mask": valid_mask,
            "pf_rows": pf_rows,
            "pf_cols": pf_cols,
            "other_rows": other_rows,
            "other_cols": other_cols,
            "n_valid": int(valid_mask.sum()),
            "n_pf": len(pf_rows),
            "n_other": len(other_rows),
            "transform": transform,
            "crs": crs,
        }

        ref_info_dict[region] = {
            "shape": arr.shape,
            "profile": profile,
        }

        print(
            f"{region}: valid={island_info[region]['n_valid']}, "
            f"PF={island_info[region]['n_pf']}, Other={island_info[region]['n_other']}"
        )

    # --------------------------------------------------
    # 2. Decide total samples per island
    # --------------------------------------------------
    if sampling_flag == 'cstrat':
        total_valid = sum(island_info[r]["n_valid"] for r in regions)
        fractions = np.array(
            [island_info[r]["n_valid"] / total_valid for r in regions],
            dtype=float
        )
        raw_totals = fractions * total_samples
        region_totals = allocate_stratified_counts(raw_totals, total_samples)
        samples_per_region = {r: int(n) for r, n in zip(regions, region_totals)}

    elif sampling_flag == 'cequal':
        total_valid = sum(island_info[r]["n_valid"] for r in regions)
        fractions = np.array(
            [island_info[r]["n_valid"] / total_valid for r in regions],
            dtype=float
        )
        raw_totals = fractions * total_samples
        region_totals = allocate_even_counts(raw_totals, total_samples)
        samples_per_region = {r: int(n) for r, n in zip(regions, region_totals)}

    elif sampling_flag == 'iequal':
        if samples_per_island is None:
            raise ValueError("samples_per_island must be provided for 'iequal'")
        if samples_per_island % 2 != 0:
            raise ValueError("samples_per_island must be even for 50:50 sampling")
        samples_per_region = {r: int(samples_per_island) for r in regions}

    else:
        raise ValueError(f"Unknown sampling_flag: {sampling_flag}")
    
    print("Samples per region:", samples_per_region)

    # --------------------------------------------------
    # 3. Sample each island
    # --------------------------------------------------
    sample_records = []
    sample_rows_cols_dict = {}
    feature_id = 0

    for region in regions:
        info = island_info[region]
        transform = info["transform"]
        crs = info["crs"]

        n_total = samples_per_region[region]

        if 'cstrat' == sampling_flag:
            total_candidates = info["n_pf"] + info["n_other"]

            if total_candidates == 0:
                n_pf_target = 0
                n_other_target = 0
            else:
                pf_fraction = info["n_pf"] / total_candidates
                n_pf_target = int(round(n_total * pf_fraction))
                n_other_target = n_total - n_pf_target

        elif 'equal' in sampling_flag:
            n_pf_target = n_total // 2
            n_other_target = n_total // 2

        else:
            raise ValueError(f"Unsupported sampling_method: {sampling_flag}")

        n_pf_sample = min(n_pf_target, info["n_pf"])
        n_other_sample = min(n_other_target, info["n_other"])

        if n_pf_sample < n_pf_target:
            print(f"Warning: {region} PF shortage ({n_pf_sample} < {n_pf_target})")
        if n_other_sample < n_other_target:
            print(f"Warning: {region} Other shortage ({n_other_sample} < {n_other_target})")

        pf_rows_s = np.array([], dtype=int)
        pf_cols_s = np.array([], dtype=int)
        other_rows_s = np.array([], dtype=int)
        other_cols_s = np.array([], dtype=int)

        if n_pf_sample > 0:
            pf_idx = rng.choice(info["n_pf"], size=n_pf_sample, replace=False)
            pf_rows_s = info["pf_rows"][pf_idx]
            pf_cols_s = info["pf_cols"][pf_idx]

        if n_other_sample > 0:
            other_idx = rng.choice(info["n_other"], size=n_other_sample, replace=False)
            other_rows_s = info["other_rows"][other_idx]
            other_cols_s = info["other_cols"][other_idx]

        sample_rows_cols_dict[region] = {
            "pf_rows": pf_rows_s,
            "pf_cols": pf_cols_s,
            "other_rows": other_rows_s,
            "other_cols": other_cols_s,
        }

        # ----------------------------------------------
        # Build point records for shapefile output
        # ----------------------------------------------
        for r, c in zip(pf_rows_s, pf_cols_s):
            x, y = xy(transform, r, c, offset="center")
            sample_records.append(
                {
                    "region": region,
                    "class": 2,
                    "row": int(r),
                    "col": int(c),
                    "id": int(feature_id),
                    "geometry": Point(x, y),
                }
            )
            feature_id += 1

        for r, c in zip(other_rows_s, other_cols_s):
            x, y = xy(transform, r, c, offset="center")
            sample_records.append(
                {
                    "region": region,
                    "class": 1,
                    "row": int(r),
                    "col": int(c),
                    "id": int(feature_id),
                    "geometry": Point(x, y),
                }
            )
            feature_id += 1
            
    for region in regions:
        info = sample_rows_cols_dict[region]

        n_pf = len(info["pf_rows"])
        n_other = len(info["other_rows"])

        print(f"{region}: PF={n_pf}, Other={n_other}, Total={n_pf + n_other}")
        
    # --------------------------------------------------
    # 4. Save output
    # --------------------------------------------------
    if output_mode == "shp":
        # Use CRS from the first island
        first_crs = island_info[regions[0]]["crs"]
        save_samples_as_shapefile(out_step, sample_records, first_crs, out_folder, mmu_kernel_size, composite_type, False, 0)

    elif output_mode == "tif":
        save_samples_as_tif(out_step, sample_rows_cols_dict, ref_info_dict, out_folder, mmu_kernel_size, composite_type)

    else:
        raise ValueError("output_mode must be either 'shapefile' or 'tif'")

    return sample_records, sample_rows_cols_dict


# --------------------------------------------------
# Helper: allocate class counts with minimum fraction
# --------------------------------------------------
def allocate_class_counts_with_min_fraction(class_counts_dict, n_total, min_fraction=0.03, min_apply_threshold=0.0001):
    """
    Allocate n_total samples across classes based on class fractions,
    while forcing each present class to have at least min_fraction.
    """
    present_classes = [cls for cls, cnt in class_counts_dict.items() if cnt > 0]

    # No candidates
    if len(present_classes) == 0 or n_total == 0:
        return {cls: 0 for cls in class_counts_dict.keys()}

    total_candidates = sum(class_counts_dict[cls] for cls in present_classes)

    # Original class fractions
    frac_dict = {
        cls: class_counts_dict[cls] / total_candidates
        for cls in present_classes
    }

    # Apply minimum fraction only when original fraction is not extremely tiny
    frac_floor = {}
    for cls in present_classes:
        original_frac = frac_dict[cls]

        if original_frac < min_apply_threshold:
            # keep original fraction; do not force minimum proportion
            frac_floor[cls] = original_frac
        else:
            # apply minimum proportion floor
            frac_floor[cls] = max(original_frac, min_fraction)

    # Renormalize to sum to 1
    frac_sum = sum(frac_floor.values())
    frac_norm = {
        cls: frac_floor[cls] / frac_sum
        for cls in present_classes
    }

    # Raw counts
    raw_counts = {
        cls: frac_norm[cls] * n_total
        for cls in present_classes
    }

    # Integer allocation using floor + remainder
    alloc = {
        cls: int(np.floor(raw_counts[cls]))
        for cls in present_classes
    }

    remainder = n_total - sum(alloc.values())
    if remainder > 0:
        # Give the remainder to largest fractional parts
        order = sorted(
            present_classes,
            key=lambda cls: raw_counts[cls] - alloc[cls],
            reverse=True
        )
        for i in range(remainder):
            alloc[order[i % len(order)]] += 1

    # Add zero for absent classes
    out = {}
    for cls in class_counts_dict.keys():
        out[cls] = alloc.get(cls, 0)

    return out


if __name__ == "__main__":
    main()