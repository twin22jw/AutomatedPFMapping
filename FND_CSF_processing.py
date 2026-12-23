# Author: Ji Won Suh

import scriptconfig as scfg
import numpy as np
import os, sys, time, shutil
import rasterio
from osgeo import gdal_array
from rasterio.merge import merge
from rasterio.windows import from_bounds
from scipy.ndimage import label, generate_binary_structure
from skimage.morphology import erosion
from os.path import join, exists
from osgeo import gdal, gdal_array

"""
This script identifies and filters out non-resilient disturbances 
using COLD (Zhu et al., 2020) time series data 
to improve the purity of primary forest training samples.

We assume that primary forests have not experienced non-resilient
disturbances during the satellite observation period. A disturbance is
classified as non-resilient when the change in NBR between the pre- and
post-disturbance periods exceeds 0.05, following Hong et al. (2025, RSE).

"""

# defining data type for COLD reccg format
dt = np.dtype([('t_start', np.int32),
               ('t_end', np.int32),
               ('t_break', np.int32),
               ('pos', np.int32),
               ('num_obs', np.int32),
               ('category', np.short),
               ('change_prob', np.short),
               ('coefs', np.float32, (7, 8)), # note that the slope coefficient was scaled up by 10000
               ('rmse', np.float32, 7),
               ('magnitude', np.float32, 7)])

tile_size = 2500
block_size = 250


class FilterDist(scfg.DataConfig):
    """
    ### slurm bash script example ###
    REGION=$1 # e.g., 'HIS'
    INPUT_STEP=$2 # e.g., 'GFW_resCOLD'
    ROOT_PATH=$3 # e.g., root directory where data stored
    COMPOSITE=$4 # e.g., 'GreedyMaxMin6'
    MIN_CLASS_FRACTION=$5 # e.g., '0.01'

    python3 FND_CFS_processing.py \
        --rank=$SLURM_ARRAY_TASK_ID \
        --n_cores=$SLURM_ARRAY_TASK_MAX \
        --region=$REGION \
        --input_step=$INPUT_STEP \
        --rootpath=$ROOT_PATH \
        --composite_type=$COMPOSITE \
        --resilientPF=True \
        --kernel_size=7 \
        --mmu_erosion=True \
        --PDF_flag=True \
        --min_class_fraction=$MIN_CLASS_FRACTION

    """
    rank = scfg.Value(None, help='number of rank')
    n_cores = scfg.Value(None, help='number of cores')
    region = scfg.Value(None, help='region: PRI, CUBA')
    input_step = scfg.Value('GFW_TM_COLD', help='input step name')
    rootpath = scfg.Value(None, help='root path')
    composite_type = scfg.Value('NoComposite', help='composite type: NoComposite, GreedyMaxMin6')
    resilientPF = scfg.Value(True, help='whether to apply resilient PF filtering')
    kernel_size = scfg.Value(7, help='mmu erosion kernel size, 7 is default')
    mmu_erosion = scfg.Value(True, help='mmu erosion applied after filtering disturbance')
    PDF_flag = scfg.Value(True)
    min_class_fraction = scfg.Value(None, help='min_class_fraction for PF class')


def main(cmdline=1, **kwargs):
    config = FilterDist.cli(cmdline=cmdline, data=kwargs, strict=True)
    print(config)
        
    # define config variables
    rank = config['rank']
    n_cores = config['n_cores']
    region = config['region']
    input_step = config['input_step']
    rootpath = config['rootpath']
    composite_type = config['composite_type']
    resilientPF = config['resilientPF']
    kernel_size = config['kernel_size']
    mmu_erosion = config['mmu_erosion']
    PDF_flag = config['PDF_flag']
    min_class_fraction = config['min_class_fraction']
    if min_class_fraction is None:
        min_fraction_flag = ''
    else:
        min_fraction_flag = int(min_class_fraction*100)
        
    if resilientPF:
        if 'resCOLD' not in input_step:
            input_step = input_step.replace('COLD', 'resCOLD')
        resilient_flag = 'resCOLD'
    else:
        resilient_flag = 'COLD'
    processing_folder = join(rootpath, 'AutomatedPFmapping', composite_type)
    os.makedirs(processing_folder, exist_ok=True)
        
    with open(join(processing_folder, "config.txt"), "w") as f:
        f.write(str(config))
        
    tile_reference_folder = join(rootpath, "data", "topography", region)
    
    # To make it parallel process, it will work on tile-based & block-based approach
    tilelevel_input_folder = join(processing_folder, input_step, f"{region}_tiles")
    if not exists(tilelevel_input_folder):
        tilelevel_input_folder = join(processing_folder, 
                                      input_step,
                                      f"{region}_tiles")

    output_root = join(processing_folder, f"{input_step}_{resilient_flag}", region)
    if PDF_flag:
        if 'cstrat' in input_step:
            island_out_tif = join(processing_folder, 
                                f"{input_step}_{resilient_flag}", 
                                f"{region}_{input_step}_{resilient_flag}_minprop{min_fraction_flag}_3class_mosaic_mmu{kernel_size}.tif")            
        else:
            island_out_tif = join(processing_folder, 
                                f"{input_step}_{resilient_flag}", 
                                f"{region}_{input_step}_{resilient_flag}_3class_mosaic_mmu{kernel_size}.tif")
    else:
        island_out_tif = join(processing_folder, 
                    f"{input_step}_{resilient_flag}", 
                    f"{region}_{input_step}_{resilient_flag}_mosaic_mmu{kernel_size}.tif")

    os.makedirs(output_root, exist_ok=True)
    
    all_ready_tif = False
    expected_tile_tifs = []
    ##############
    #    STEP1   # 
    ##############
    # rank 1 will check tile-level input, if not exist, 
    # it will generate them by cropping from tile-level reference
    if exists(island_out_tif):
        print(f"{island_out_tif} already exists, skipping all steps and exiting")
        return
    
    tilename_list, expected_tile_inputs = build_tilelevel_inputs(
        rank=rank,
        rootpath=rootpath,
        processing_folder=processing_folder,
        region=region,
        input_step=input_step,
        kernel_size=kernel_size,
        tilelevel_input_folder=tilelevel_input_folder,
        tile_reference_folder=tile_reference_folder,
        PDF_flag=PDF_flag,
        min_fraction_flag=min_fraction_flag
    )

    wait_for_expected_files(
        expected_files=expected_tile_inputs,
        label="tile-level input tif files",
        rank=rank,
        sleep_seconds=10,
        max_wait_seconds=900
    )

    print("step 1 done: tile-level inputs ready, starting block processing")

    ##############
    #    STEP2   # 
    ##############
    # All ranks will process assigned block-level filtering disturbance jobs and save block-level npy.
    tile_reccg_pairs = build_tile_reccg_pairs(
        rootpath=rootpath,
        region=region,
        composite_type=composite_type,
        tilename_list=tilename_list
    )
    
    expected_npy_files = []
    for tilename, reccg_file in tile_reccg_pairs:
        blockname = os.path.basename(reccg_file).split("_reccg.npy")[0]
        if PDF_flag:
            if 'cstrat' in input_step:
                expected_npy_files.append(
                join(output_root, tilename, f"{blockname}_{input_step}_{resilient_flag}_minprop{min_fraction_flag}_3class.npy")
            )                
            else:
                expected_npy_files.append(
                join(output_root, tilename, f"{blockname}_{input_step}_{resilient_flag}_3class.npy")
            )
                
        else:
            expected_npy_files.append(
                join(output_root, tilename, f"{blockname}_{input_step}_{resilient_flag}.npy")
            )
    
    filtering_disturbance(
        rank=rank,
        n_cores=n_cores,
        tile_reccg_pairs=tile_reccg_pairs,
        dt=dt,
        rootpath=rootpath,
        input_step=input_step,
        composite_type=composite_type,
        resilient_flag=resilient_flag,
        region=region,
        tilelevel_input_folder=tilelevel_input_folder,
        output_root=output_root,
        PDF_flag=PDF_flag,
        kernel_size=kernel_size,
        min_fraction_flag=min_fraction_flag
    )

    if rank != 1:
        print(f"Rank {rank} is done, exiting")
        sys.exit(0)
        
    all_ready_npy = wait_for_expected_files(
        expected_files=expected_npy_files,
        label="block-level npy files",
        rank=rank,
        sleep_seconds=30,
        max_wait_seconds=3600
    )
    
    print('step 2 done')
    
    ##############
    #    STEP3   # 
    ##############
    # Assesmble block-level npy into tile-level tif by rank 1, 
    # and wait for all tile-level tif ready.
    if all_ready_npy:
        print("step3: All block-level npy files are ready, starting to assemble tile-level tif")

        expected_tile_tifs = assemble_tile_tifs(
            rank=rank,
            tilename_list=tilename_list,
            output_root=output_root,
            rootpath=rootpath,
            region=region,
            input_step=input_step,
            resilient_flag=resilient_flag,
            PDF_flag=PDF_flag,
            min_fraction_flag=min_fraction_flag
        )

        all_ready_tif = wait_for_expected_files(
            expected_files=expected_tile_tifs,
            label="tile-level tif files",
            rank=rank,
            sleep_seconds=10,
            max_wait_seconds=3600
        )
        
    print("step 3 done")
    
    ##############
    #    STEP4   # 
    ##############
    # Merge tile-level tif into island-level tif by rank 1, 
    # and then clean up block-level npy folders.
    if rank == 1 and all_ready_tif:
        print("step4: All block-level npy files are ready, starting to assemble tile-level tif")
        merge_tiles_to_island(
            rank=rank,
            expected_tile_tifs=expected_tile_tifs,
            island_out_tif=island_out_tif,
            rootpath=rootpath,
            region=region,
            mmu_erosion=mmu_erosion,
            kernel_size=kernel_size,
            PDF_flag=PDF_flag
        )

        cleanup_block_npy(
            rank=rank,
            tilename_list=tilename_list,
            output_root=output_root,
            island_out_tif=island_out_tif,
        )
        
    print("all steps completed successfully")

            
def get_tile_names(reference_folder):
    """
    Get tile names from DEM reference folder.
    Example:
        dem_h00v00.tif -> h00v00
    """
    tile_names = []
    for file in sorted(os.listdir(reference_folder)):
        if file.startswith("dem_h") and file.endswith(".tif"):
            tile_names.append(file.replace("dem_", "").replace(".tif", ""))
    return tile_names


def wait_for_expected_files(expected_files, label, rank, sleep_seconds=10, max_wait_seconds=3600):
    """
    Wait until all expected files exist.
    """
    waited = 0
    total = len(expected_files)

    while True:
        current = sum(exists(f) for f in expected_files)
        print(f"Rank {rank}: {current}/{total} {label} ready")

        if current == total:
            print(f"Rank {rank}: all expected {label} are ready")
            break

        if waited >= max_wait_seconds:
            missing = [f for f in expected_files if not exists(f)]
            raise TimeoutError(
                f"Timeout while waiting for {label}. Missing {len(missing)} files.\n"
                + "\n".join(missing[:10])
            )

        time.sleep(sleep_seconds)
        waited += sleep_seconds
        
    return True


def merge_blocks_to_tile(tile_folder, input_step, resilient_flag, PDF_flag, min_fraction_flag, dtype=np.uint8):
    """
    Merge block-level NPY files into one tile-level array.
    """
    n_blocks = tile_size // block_size
    merged = np.zeros((tile_size, tile_size), dtype=dtype)
    
    for row_block in range(n_blocks):
        for col_block in range(n_blocks):
            row_off = row_block * block_size
            col_off = col_block * block_size
            blockname = f"row{row_off:04d}col{col_off:04d}"
            if PDF_flag:
                if 'cstrat' in input_step:
                    block_path = join(tile_folder, f"{blockname}_{input_step}_{resilient_flag}_minprop{min_fraction_flag}_3class.npy")
                else:
                    block_path = join(tile_folder, f"{blockname}_{input_step}_{resilient_flag}_3class.npy")
                    
            else:
                block_path = join(tile_folder, f"{blockname}_{input_step}_{resilient_flag}.npy")

            if exists(block_path):
                block_data = np.load(block_path).astype(dtype)
                merged[row_off:row_off + block_size, col_off:col_off + block_size] = block_data
            else:
                print(f"Missing block: {block_path}")
                
    return merged


def build_tilelevel_inputs(
    rank,
    rootpath,
    processing_folder,
    region,
    input_step, 
    kernel_size,
    tilelevel_input_folder,
    tile_reference_folder,
    PDF_flag,
    min_fraction_flag
):
    """
    Only rank 1 generates tile-level input tif files if missing.
    Others wait later.
    """
    tile_names = get_tile_names(tile_reference_folder)

    if input_step == "GFW":
        mosaic_path = join(
            rootpath,
            "AutomatedPFmapping_1984-2024_disturbance",
            input_step,
            f"GFW_2001_{region}_reclass.tif"
        )
    else:
        if PDF_flag:
            candidate_paths = [
                join(
                    processing_folder,
                    input_step,
                    f"{region}_{input_step}_3class_mosaic_mmu{kernel_size}.tif"
                ),
                join(
                    processing_folder,
                    input_step,
                    f"{region}_{input_step}_minprop{min_fraction_flag}_3class_mosaic_mmu{kernel_size}.tif"
                ),
                join(
                    processing_folder,
                    input_step,
                    f"mmu{kernel_size}",
                    f"{region}_{input_step}_3class_mosaic.tif"
                ),
                join(
                    processing_folder,
                    input_step,
                    f"mmu{kernel_size}",
                    f"{region}_{input_step}_3class.tif"
                ),
                join(
                    processing_folder,
                    input_step,
                    f"mmu{kernel_size}",
                    f"{region}_{input_step}_minprop{min_fraction_flag}_3class.tif"
                ),
            ]

        else:
            candidate_paths = [
                join(
                    processing_folder,
                    input_step,
                    f"{region}_{input_step}_mosaic_mmu{kernel_size}.tif"
                ),
                join(
                    processing_folder,
                    input_step,
                    f'mmu{kernel_size}',
                    f"{region}_{input_step}_mosaic.tif"
                ),
                join(
                    processing_folder,
                    input_step,
                    f'mmu{kernel_size}',
                    f"{region}_{input_step}.tif"
                )]
            
        mosaic_path = next(
            (path for path in candidate_paths if exists(path)),
            None
        )

    if PDF_flag:
        if 'cstrat' in input_step:
            expected_tile_inputs = [
            join(tilelevel_input_folder, f"{region}_{input_step}_{tile_name}_mmu{kernel_size}_minprop{min_fraction_flag}_3class.tif")
            for tile_name in tile_names
        ]    
        else:
            expected_tile_inputs = [
            join(tilelevel_input_folder, f"{region}_{input_step}_{tile_name}_mmu{kernel_size}_3class.tif")
            for tile_name in tile_names
        ]
            
    else:
        expected_tile_inputs = [
        join(tilelevel_input_folder, f"{region}_{input_step}_{tile_name}_mmu{kernel_size}.tif")
        for tile_name in tile_names
    ]

    if rank == 1:
        missing_inputs = [f for f in expected_tile_inputs if not exists(f)]

        if len(missing_inputs) > 0:
            print(f"Rank 1: generating {len(missing_inputs)} missing tile-level input tif files")
            os.makedirs(tilelevel_input_folder, exist_ok=True)

            with rasterio.open(mosaic_path) as src_mosaic:
                for tile_name in tile_names:
                    if PDF_flag:
                        if 'cstrat' in input_step:
                            out_path = join(
                            tilelevel_input_folder,
                            f"{region}_{input_step}_{tile_name}_mmu{kernel_size}_minprop{min_fraction_flag}_3class.tif"
                        )
                        else:
                            out_path = join(
                            tilelevel_input_folder,
                            f"{region}_{input_step}_{tile_name}_mmu{kernel_size}_3class.tif"
                        )
                            
                    else:
                        out_path = join(
                            tilelevel_input_folder,
                            f"{region}_{input_step}_{tile_name}_mmu{kernel_size}.tif"
                        )

                    if exists(out_path):
                        continue

                    reference_path = join(tile_reference_folder, f"dem_{tile_name}.tif")
                    with rasterio.open(reference_path) as ref_src:
                        bounds = ref_src.bounds
                        window = from_bounds(*bounds, transform=src_mosaic.transform)
                        out_image = src_mosaic.read(1, window=window)
                        out_transform = src_mosaic.window_transform(window)
                        out_meta = src_mosaic.meta.copy()
                        out_meta.update({
                            # FIXME: error occur for CUBA h15v02, h15v03
                            "height": tile_size, # out_image.shape[0],
                            "width": tile_size, # out_image.shape[1],
                            "transform": out_transform,
                            "count": 1,
                            "compress": "LZW",
                            "nodata": 0
                        })

                        with rasterio.open(out_path, "w", **out_meta) as dst:
                            dst.write(out_image, 1)

                    print(f"Rank 1 saved tile input: {out_path}")
        else:
            print("Rank 1: all tile-level input tif files already exist")

    return tile_names, expected_tile_inputs



def build_tile_reccg_pairs(rootpath, region, composite_type, tilename_list):
    """
    Build a list of (tilename, reccg_file) pairs for existing COLD reccg block files.

    Parameters
    ----------
    rootpath : str
        Root path of the project.
    region : str
        Region name.
    composite_type : str
        Composite type used in the COLD output folder name.
    tilename_list : list of str
        List of tile names.

    Returns
    -------
    tile_reccg_pairs : list of tuple
        List of (tilename, reccg_file) pairs.
    """
    tile_reccg_pairs = []

    n_blocks = tile_size // block_size
    row_offsets = [f"{i * block_size:04d}" for i in range(n_blocks)]
    col_offsets = [f"{j * block_size:04d}" for j in range(n_blocks)]

    for tilename in tilename_list:
        reccg_folder = join(
            rootpath,
            'results',
            region,
            f'COLD_output_{composite_type}_prob0.95_conse4_1982to2025',
            tilename
        )

        for row_id in row_offsets:
            for col_id in col_offsets:
                reccg_file = join(
                    reccg_folder,
                    f'row{row_id}col{col_id}_reccg.npy'
                )

                if exists(reccg_file):
                    tile_reccg_pairs.append((tilename, reccg_file))

    return tile_reccg_pairs


def get_pixel_position_from_tile(row, col, tilename):
    block_row_idx = row // block_size
    block_col_idx = col // block_size
    row_off = block_row_idx * block_size
    col_off = block_col_idx * block_size

    # get row, col index in tile
    inner_row = row % block_size
    inner_col = col % block_size

    # block_id: "row####col####" format
    blockname = f"row{row_off:04d}col{col_off:04d}"

    # define position (pos) to match with COLD reccg file (pos starts from 1)
    pos = inner_row * block_size + inner_col + 1

    return {
        "tilename": tilename,
        "blockname": blockname,
        "inner_row": int(inner_row),          # 0..249
        "inner_col": int(inner_col),          # 0..249
        "pos": int(pos),
    }


def standard_CCD(time_series, parameter):
    """
        the

    Args:
        time_series: time series of array datenum
        parameter: harmonic function coefficient

    Returns:
        _type_: _description_
    """
    pi = np.pi
    omega = 2 * pi / 365.25
    surface_reflectance = np.dot(np.array([np.ones(np.shape(time_series)), time_series / 10000,
                                           np.cos(omega * time_series), np.sin(omega * time_series),
                                           np.cos(2 * omega * time_series), np.sin(2 * omega * time_series),
                                           np.cos(3 * omega * time_series), np.sin(3 * omega * time_series)]).T, parameter)
    return surface_reflectance


def extract_PF_info(tif_path,
                        tilename,
                        blockname,
                        pf_value=2,
                        max_points=None,
                        PDF_flag=True
                        ):
    """
    Filtering disturbance will be applied to PF pixels.
    This function allows for extracting information of PF pixels 
    for filetering disturbance based on COLD.

    Args:
        tif_path (_type_): _description_
        tilename (_type_): _description_
        blockname (_type_): _description_
        value (int, optional): _description_. Defaults to 2.
        max_points (_type_, optional): _description_. Defaults to None.

    Returns:
        _type_: _description_
    """
    out = {}
    block_row_name = int(blockname[3:7])
    block_col_name = int(blockname[10:14])
    
    with rasterio.open(tif_path) as src:
        arr = src.read(1)
        arr = arr[block_row_name:block_row_name+block_size, block_col_name:block_col_name+block_size]
    
    if PDF_flag:
        rr, cc = np.where((arr == 2) | (arr == 3))
    else:
        rr, cc = np.where(arr == pf_value)

    if max_points is not None and rr.size > max_points:
        idx = np.random.choice(rr.size, size=max_points, replace=False)
        rr, cc = rr[idx], cc[idx]

    for r, c in zip(rr, cc):
        info = get_pixel_position_from_tile(
            int(r), int(c), tilename
        )
        out[(int(r), int(c))] = {
            "tilename": tilename,
            "blockname": blockname,
            "inner_row": info["inner_row"],
            "inner_col": info["inner_col"],
            "pos": info["pos"],
        }
    return out


def filtering_disturbance(
    rank,
    n_cores,
    tile_reccg_pairs,
    dt,
    rootpath,
    input_step,
    composite_type,
    resilient_flag,
    region,
    tilelevel_input_folder,
    output_root,
    PDF_flag,
    kernel_size,
    min_fraction_flag
):
    """
    All ranks process assigned block-level jobs and save block-level npy.
    """
    

    ranks_percore = int(np.ceil(len(tile_reccg_pairs) / n_cores))
    cached_input_path = None
    cached_tile_array = None

    for i in range(ranks_percore):
        index = n_cores * i + rank - 1
        if index > len(tile_reccg_pairs) - 1:
            break

        tilename, reccg_path = tile_reccg_pairs[index]

        out_folder = join(output_root, tilename)
        os.makedirs(out_folder, exist_ok=True)
        
        blockname = os.path.basename(reccg_path).split("_reccg.npy")[0]
        if PDF_flag:
            if 'cstrat' in input_step:
                out_file_name = join(out_folder, f"{blockname}_{input_step}_{resilient_flag}_minprop{min_fraction_flag}_3class.npy")
                input_path = join(tilelevel_input_folder,
                                f"{region}_{input_step}_{tilename}_mmu{kernel_size}_minprop{min_fraction_flag}_3class.tif")
            else:
                out_file_name = join(out_folder, f"{blockname}_{input_step}_{resilient_flag}_3class.npy")
                input_path = join(tilelevel_input_folder,
                                f"{region}_{input_step}_{tilename}_mmu{kernel_size}_3class.tif")
                
        else:
            input_path = join(tilelevel_input_folder,
                            f"{region}_{input_step}_{tilename}_mmu{kernel_size}.tif")
            out_file_name = join(out_folder, f"{blockname}_{input_step}_{resilient_flag}.npy")
        
        if exists(out_file_name):
            print(f"Rank {rank}: skip existing {out_file_name}")
            continue

        # cold_block = np.array(np.load(reccg_path), dtype=dt)
        # cold_block.sort(order="pos")

        result = extract_PF_info(input_path, tilename, blockname, pf_value=2)

        if cached_input_path != input_path:
            cached_tile_array = gdal_array.LoadFile(input_path)
            cached_input_path = input_path

        row_start = int(blockname[3:7])
        col_start = int(blockname[10:14])

        out_mask = cached_tile_array[
            row_start:row_start + block_size,
            col_start:col_start + block_size
        ].copy()

        tile_col = int(tilename[1:3])
        tile_row = int(tilename[4:6])

        tile_row_start = tile_row * tile_size
        tile_col_start = tile_col * tile_size
        global_row_start = tile_row_start + row_start
        global_col_start = tile_col_start + col_start

        break_path = join(rootpath, 'results', region, f'COLD_output_{composite_type}_prob0.95_conse4_1982to2025',
                          'break_map', 'mosaic', f'mosaic_{region}_{composite_type}_frequency_dist_map_2000_2024.tif')
        with rasterio.open(break_path) as historic_break:
            cumulative_break = historic_break.read()

        break_block = cumulative_break[0,
            global_row_start:global_row_start + block_size,
            global_col_start:global_col_start + block_size
        ]
        print(out_mask.shape) # 250, 250
        out_mask = np.where(break_block >= 1, 1, out_mask)        # for (_, _), info in result.items():
        #     pos = info["pos"]
        #     row_in_block = info["inner_row"]
        #     col_in_block = info["inner_col"]
        #     target_cold = cold_block[cold_block["pos"] == pos]

        #     if len(target_cold) > 1: # if break found in COLD
        #         if resilient_flag == 'COLD': # Not consider resilientPF
        #             out_mask[row_in_block, col_in_block] = 1
        #         else:
        #             # NBR thresholding
        #             for seg_idx, curve in enumerate(target_cold):
        #                 ccd_coefs_before = target_cold[seg_idx]["coefs"]
        #                 array_t_end = target_cold[seg_idx]["t_end"]

        #                 time_series_before = np.arange(array_t_end - 365, array_t_end)
        #                 nir_ts_before = standard_CCD(time_series_before, ccd_coefs_before[3, :])
        #                 swir2_ts_before = standard_CCD(time_series_before, ccd_coefs_before[5, :])
        #                 nbr_before = (nir_ts_before - swir2_ts_before) / (nir_ts_before + swir2_ts_before)

        #                 time_series_after = np.arange(array_t_end, array_t_end + 365)

        #                 try:
        #                     ccd_coefs_after = target_cold[seg_idx + 1]["coefs"]
        #                 except IndexError:
        #                     continue

        #                 nir_ts_after = standard_CCD(time_series_after, ccd_coefs_after[3, :])
        #                 swir2_ts_after = standard_CCD(time_series_after, ccd_coefs_after[5, :])
        #                 nbr_after = (nir_ts_after - swir2_ts_after) / (nir_ts_after + swir2_ts_after)

        #                 if np.abs(np.nanmax(nbr_after) - np.nanmax(nbr_before)) > 0.05:
        #                     out_mask[row_in_block, col_in_block] = 1 # above NBR threshold --> non-PF
                        
        np.save(out_file_name, out_mask)
        print(f"Rank {rank}: saved {out_file_name}")


def assemble_tile_tifs(
    rank,
    tilename_list,
    output_root,
    rootpath,
    region,
    input_step,
    resilient_flag,
    PDF_flag,
    min_fraction_flag
):
    """
    Rank 1 assembles block-level npy into tile-level tif.
    """
    expected_tile_tifs = []
    for tilename in tilename_list:
        tile_folder = join(output_root, tilename)
        if PDF_flag:
            if 'cstrat' in input_step:
                out_tile_tif = join(output_root, f"{tilename}_minprop{min_fraction_flag}_3class.tif")
            else:
                out_tile_tif = join(output_root, f"{tilename}_3class.tif")            
        else:
            out_tile_tif = join(output_root, f"{tilename}.tif")

        ref_path = join(rootpath, "data", "single_path", region, f"{tilename}.tif")

        expected_tile_tifs.append(out_tile_tif)
        if exists(out_tile_tif):
            print(f"Rank {rank}: tile tif already exists, skip {out_tile_tif}")
            continue

        merged_mask = merge_blocks_to_tile(
            tile_folder=tile_folder,
            input_step=input_step,
            resilient_flag=resilient_flag,
            PDF_flag=PDF_flag,
            min_fraction_flag=min_fraction_flag,
            dtype=np.uint8
        )

        with rasterio.open(ref_path) as ref:
            profile = ref.profile.copy()
            profile.update({
                "height": merged_mask.shape[0],
                "width": merged_mask.shape[1],
                "count": 1,
                "dtype": merged_mask.dtype,
                "compress": "LZW",
                "nodata": 0
            })

            with rasterio.open(out_tile_tif, "w", **profile) as dst:
                dst.write(merged_mask, 1)

        print(f"Rank {rank}: saved tile-level tif {out_tile_tif}")

    return expected_tile_tifs


def merge_tiles_to_island(rank, expected_tile_tifs, island_out_tif, rootpath, region, mmu_erosion, kernel_size, PDF_flag):
    """
    Rank 1 merges tile-level tif files into island-level tif.
    """
    if exists(island_out_tif):
        print(f"Rank {rank}: island tif already exists, skip merge: {island_out_tif}")
        return

    src_files_to_mosaic = []
    try:
        for fp in expected_tile_tifs:
            src_files_to_mosaic.append(rasterio.open(fp))

        mosaic, out_trans = merge(src_files_to_mosaic)

        out_meta = src_files_to_mosaic[0].meta.copy()
        out_meta.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": out_trans,
            "count": mosaic.shape[0],
            "compress": "LZW",
            "nodata": 0
        })

        reference_img = join(rootpath, "data", "single_path", f"{region}_inland_mask.tif")
        
        with rasterio.open(reference_img) as ref:
            mask = ref.read(1)

        mosaic_2d = mosaic[0]
        mosaic_masked_2d = np.where(mask == 0, 0, mosaic_2d)
        if mmu_erosion:
            mosaic_masked_2d = mmu_core_area_process(mosaic_masked_2d, kernel_size, PDF_flag)
        
        mosaic_masked = mosaic_masked_2d[np.newaxis, :, :]
        with rasterio.open(island_out_tif, "w", **out_meta) as dest:
            dest.write(mosaic_masked)
            
        add_pyramids_color(island_out_tif, PDF_flag)
        print(f"Rank {rank}: saved merged regional raster: {island_out_tif}")

    finally:
        for src in src_files_to_mosaic:
            src.close()


def cleanup_block_npy(rank, tilename_list, output_root, island_out_tif):
    """
    Rank 1 removes block-level npy folders after island tif is confirmed.
    """
    if not exists(island_out_tif):
        # print(f"Rank {rank}: island tif not found, skip cleanup for safety")
        return

    print(f"Rank {rank}: island tif confirmed, deleting temp files")
    # for tilename in tilename_list:
    #     tile_folder = join(output_root, tilename)
    #     if exists(tile_folder):
    #         shutil.rmtree(tile_folder)

    if exists(output_root):
        shutil.rmtree(output_root)

    print(f"Rank {rank}: cleanup completed")


def mmu_core_area_process(img_lc, kernel_size, PDF_flag, connectivity=8):
    # Extract PF mask
    if PDF_flag:
        pf_mask = ((img_lc == 2) | (img_lc == 3))
    else:
        pf_mask = (img_lc == 2)
    
    erosion_structure = np.ones((kernel_size, kernel_size))
    # Core PF pixels via erosion
    core_pf = erosion(pf_mask, erosion_structure)

    # Label PF clusters - 8-connectivity (2,2)
    if connectivity == 8:
        labeled_clusters, num_features = label(pf_mask, structure=generate_binary_structure(2, 2))
    else:
        labeled_clusters, num_features = label(pf_mask, structure=generate_binary_structure(2, 1))
        
    label_cluster_with_core_pf = labeled_clusters[core_pf]
    mask_cluster_with_core_pf = np.isin(labeled_clusters, label_cluster_with_core_pf)  # mask to get the PF clusters contain the core PF structure
    
    img_lc_filter = img_lc.copy()
    img_lc_filter[(pf_mask) & (~mask_cluster_with_core_pf)] = 1  # convert small/non-core PF to SF

    return img_lc_filter


def add_pyramids_color(filename_tif, PDF_flag, list_overview=None):
    """
        add pyramids and color table in the tif file
    """

    if list_overview is None:
        list_overview = [2, 4, 8, 16, 32, 64]

    if PDF_flag:
        colors = np.array([np.array([255, 255, 255, 255]),    # Ocean
                np.array([179, 175, 164, 255]),    # Barren                  
                np.array([29, 101, 51, 255]),      # Primary wet forest
                np.array([104, 171, 95, 255])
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


if __name__ == '__main__':
    main()