# Author: Ji Won Suh

import numpy as np
import os, sys, time, glob
from os.path import join, exists
import pandas as pd
import joblib
from datetime import datetime
import json as js
from osgeo import gdal, gdal_array, gdalconst
import fiona
import logging
from scipy.ndimage import label, generate_binary_structure
from skimage.morphology import erosion
import scriptconfig as scfg
import warnings
warnings.filterwarnings('ignore')

NBands, NRow, NCol = 8, 2500, 2500
Block_Size = 250


class COLDclassificationPred(scfg.DataConfig):
    """
    ### slurm bash script example ###
    ROOT_PATH=$1 # e.g., root directory where data stored
    REGION=$2
    INPUT_STEP=$3 # e.g., 'GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat_TS'
    COMPOSITE=$4 # e.g., 'GreedyMaxMin6', 'GreedyMaxMin12', 'NoComposite'
    MIN_CLASS_FRACTION=$5 # e.g., '0.01'

    python3 COLD_classification_prediction.py \
        --rank=$SLURM_ARRAY_TASK_ID \
        --n_cores=$SLURM_ARRAY_TASK_MAX \
        --rootpath=$ROOT_PATH \
        --region=$REGION \
        --input_step=$INPUT_STEP \
        --composite_type=$COMPOSITE \
        --resilientPF=True \
        --mmu_kernel_size=7 \
        --PDF_flag=True \
        --min_class_fraction=$MIN_CLASS_FRACTION \
        --record_start_year=2000 \
        --record_end_year=2024
    """
    rank = scfg.Value(1, help='rank of the job for parallel processing')
    n_cores = scfg.Value(16, help='number of CPU cores for parallel prediction')
    rootpath = scfg.Value(None, help='root path')
    region = scfg.Value('PRI', help='region')
    input_step = scfg.Value('GFW_COLD_TM_cequal', help='output step name')
    composite_type = scfg.Value('NoComposite', help='NoComposite or GreedyMaxMin6')
    resilientPF = scfg.Value(True)
    mmu_kernel_size = scfg.Value(7, help='mmu_kernel_size, default is 7')
    PDF_flag = scfg.Value(True, help='PDF flag')
    min_class_fraction = scfg.Value(None, help='min_class_fraction for PF class')
    record_start_year = scfg.Value(2000, help='start year')
    record_end_year = scfg.Value(2025, help='end year')
    post_processing_flag = scfg.Value(0, help='post_processing_flag, default is 0')
    
"""
This script produces annual primary forest (PF) maps by classifying COLD temporal
segments with a trained random forest (RF) model, block by block (250 x 250 pixels)
in parallel on HPC (SLURM array).

Each COLD segment is classified from 66 predictors: 63 COLD features from seven
bands (overall reflectance, slope, six harmonic coefficients, and RMSE per band)
plus elevation, slope, and aspect. Segments are labelled Other (1), primary wet
forest (2), or primary dry forest (3), and the PF probability is kept. Segment
labels are then converted to annual maps for `record_start_year`-`record_end_year`,
filling years without a segment from the adjacent segments.

After all blocks are done, rank 1 mosaics each year, applies the minimum mapping
unit (`mmu_kernel_size`; PF clusters without a core of kernel x kernel PF pixels
become Other), masks non-land pixels, and writes the annual maps. `composite_type`
selects the COLD run (e.g., GreedyMaxMin6) and `min_class_fraction` the RF model
trained with that minimum PF class fraction.

"""

def main(cmdline=1, **kwargs):
    config = COLDclassificationPred.cli(cmdline=cmdline, data=kwargs, strict=True)
    print(config)
    
    rank = config['rank']
    n_cores = config['n_cores']
    region = config['region']
    rootpath = config['rootpath']
    input_step = config['input_step']
    composite_type = config['composite_type']
    resilientPF = config['resilientPF']
    mmu_kernel_size = config['mmu_kernel_size']
    PDF_flag = config['PDF_flag']
    min_class_fraction = config['min_class_fraction']
    record_start_year = config['record_start_year']
    record_end_year = config['record_end_year']
    post_processing_flag = config['post_processing_flag']

    list_year = np.arange(record_start_year, record_end_year + 1)

    if resilientPF:
        if 'resCOLD' not in input_step:
            input_step = input_step.replace('COLD', 'resCOLD')

    #NOTE: checking this is correct
    out_step = f'{input_step}_cstrat_TS'

    if input_step.split('_')[-1] == 'TS':
        out_step = f'{input_step}_TS'

    if min_class_fraction is None:
        min_fraction_flag = 0
    else:
        min_fraction_flag = int(float(min_class_fraction)*100)
        
    if composite_type == 'NoComposite':
        composite_flag = 'NC'
    elif composite_type == 'GreedyMaxMin6':
        composite_flag = 'GMM6'
    elif composite_type == 'GreedyMaxMin12':
        composite_flag = 'GMM12'

    output_rootpath = join(rootpath, 'AutomatedPFmapping', composite_type, out_step, region)
    os.makedirs(output_rootpath, exist_ok=True)
    
    mosaic_outfolder = join(output_rootpath, 'mosaic')
    os.makedirs(mosaic_outfolder, exist_ok=True)

    rf_model_folder = join(rootpath, 'AutomatedPFmapping', composite_type, out_step, 'training_data')
    
    finished_txt = join(output_rootpath, f'{out_step}_{composite_flag}_{min_fraction_flag}_lc_finished.txt')  # .txt file to indicate the classification for each block is done

    if rank == 1:  # the first rank is used for merge and output
        max_wait = 7200  
        interval = 30
        start_time = time.time()
        while True:
            if exists(finished_txt):
                logging.info('mosaic, filter, and output the land cover map')
                
                # Get geo transform and projection from reference tif
                ref_tif = join(rootpath, 'data', 'single_path', f'{region}_reference.tif')   
                dataset = gdal.Open(ref_tif)
                dst_geotrans = dataset.GetGeoTransform()
                dst_proj = dataset.GetProjection()
                
                # mosaic the output land cover
                img_lcmap = mosaic_land_cover_map(rootpath, region, output_rootpath, list_year, record_start_year, record_end_year, composite_flag, min_fraction_flag)
                for i_year, year in enumerate(list_year):
                    if PDF_flag:
                        mosaic_out_filepath = join(mosaic_outfolder, f'{region}_{out_step}_minprop{min_fraction_flag}_3class_mmu{mmu_kernel_size}_{year}.tif')
                    else:
                        mosaic_out_filepath = join(mosaic_outfolder, f'{region}_{out_step}_mosaic_mmu{mmu_kernel_size}_{year}.tif')
                    
                    if exists(mosaic_out_filepath):
                        print(f'Mosaic land cover map for year {year} already exists, skipping...')
                        continue
                    
                    img_lcmap_eachyear = img_lcmap[i_year, :, :].copy()

                    # using the Minimum Mapping Unit to remove the scattered primary forest pixels
                    img_lcmap_eachyear = mmu_core_area_process(img_lcmap_eachyear, mmu_kernel_size, PDF_flag)
                    img_lcmap[i_year, :, :] = img_lcmap_eachyear
                    
                    # added
                    # img_lcmap_eachyear = landcover_combine(img_lcmap_eachyear)
                    
                    # mask inland
                    mask_path = join(rootpath, 'data', 'single_path', f'{region}_inland_mask.tif')
                    rasterio_mask = gdal.Open(mask_path)
                    
                    inland_mask = rasterio_mask.ReadAsArray()  # shape must match img_lcmap_eachyear
                    if inland_mask.shape != img_lcmap_eachyear.shape:
                        inland_mask = inland_mask[:img_lcmap.shape[1], :img_lcmap.shape[2]]
                        raise ValueError(f'Inland mask shape {inland_mask.shape} does not match land cover map shape {img_lcmap_eachyear.shape}')
                    
                    # Replace values in img_lcmap_eachyear where inland_mask == 0
                    img_lcmap_eachyear[inland_mask == 0] = 0  

                    # output the annual land cover map
                    filename_output = mosaic_output(mosaic_out_filepath, dst_geotrans, dst_proj, img_lcmap_eachyear)
                                
                    # add pyramids and color table in the mosaic tif file            
                    add_pyramids_color(filename_output, PDF_flag)
                    
                break

            else:
                elapsed = time.time() - start_time

                if elapsed > max_wait:
                    print(f"Timeout reached ({max_wait} sec). Exiting job.")
                    sys.exit(1)

                # print(f"Waiting... {int(elapsed)} sec elapsed")
                time.sleep(interval)
            
    else:
        offset_flag = 1  # the first rank is used for merge the land cover, an offset is needed to allocate the remaining cores
        iteration = 0
        while exists(finished_txt) == False:
            if iteration == 10:
                break

            # get the number of tasks for running
            df_all_task = get_all_task(rootpath, region, composite_type)
            df_finish_block = get_finished_task(output_rootpath, record_start_year, record_end_year, min_fraction_flag)
            df_task = get_task_block(df_all_task, df_finish_block, min_fraction_flag)

            count_block = len(df_task)
            each_core_task = int(np.ceil(count_block / (n_cores - offset_flag)))  # the number of block that each core for running

            for i in range(0, each_core_task):
                new_rank = rank - (offset_flag + 1) + i * (n_cores - offset_flag)
                if new_rank > count_block - 1:  # means that all folder has been processed
                    # print('this is the last running task')
                    break

                # land cover classification for single block
                tilename = df_task.loc[new_rank, 'tilename']
                blockname = df_task.loc[new_rank, 'blockname']                
                print(tilename, blockname)
                
                tilelevel_folder = join(output_rootpath, tilename)
                os.makedirs(tilelevel_folder, exist_ok=True)
                
                out_pth = join(tilelevel_folder, f'LC_eachyear_{record_start_year}_{record_end_year}/{tilename}_{blockname}_{composite_flag}_minprop{min_fraction_flag}_lcmap.tif')
                if exists(out_pth):
                    print(f'land cover map for {tilename} {blockname} already exists, skipping...')
                    continue
                
                # read the projection information
                dst_geotrans, src_proj = get_projection_info(rootpath, region, tilename)

                # get the output path for the tile and read the pre-trained random forest
                rf_model = join(rf_model_folder, f'rf_classifier_{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{min_fraction_flag}.joblib')
                rf_classifier = joblib.load(rf_model)
                
                # read topography information
                img_dem_block, img_slope_block, img_aspect_block = read_ancillary_data(rootpath, region, tilename, blockname)
                
                # read COLD coefficients
                filename_cold_results = join(rootpath, 'results', region, f'COLD_output_{composite_type}_prob0.95_conse4_1982to2025', tilename, f'{blockname}_reccg.npy')

                if exists(filename_cold_results):
                    try:
                        cold_block = read_cold_reccg(filename_cold_results)                    
                        img_lcmap_merge = np.zeros((len(np.arange(record_start_year, record_end_year + 1)), Block_Size, Block_Size))                    
                        # land cover classification using random forest, post-processing is applied
                        land_cover_classification(rf_classifier, cold_block, img_dem_block, img_slope_block, img_aspect_block, post_processing_flag,
                                                    tilelevel_folder, tilename, blockname, min_fraction_flag)

                        # get the land cover images from the temporal segments
                        img_lcmap_eachblock, img_lcprob_eachblock = img_lcmap_block_acquire(tilelevel_folder, tilename, blockname, min_fraction_flag, record_start_year, record_end_year)

                        # fill the missing values
                        img_lcmap_fill = landcover_fill(img_lcmap_eachblock)
                        img_lcmap_merge = img_lcmap_fill

                    except:
                        print(f'error occur reading cold block {tilename} {blockname}, skipping...')
                        cold_block = None    

                    if cold_block is None:
                        img_lcmap_merge = np.zeros((len(np.arange(record_start_year, record_end_year + 1)), Block_Size, Block_Size))
                        # img_lcprob_eachblock = np.zeros((len(np.arange(record_start_year, record_end_year + 1)), Block_Size, Block_Size))
                        print(f'No valid COLD data for {tilename} {blockname}, skipping...')
                        # continue
                else:
                    print(f'No COLD results for {tilename} {blockname}, skipping...')
                    img_lcmap_merge = np.zeros((len(np.arange(record_start_year, record_end_year + 1)), Block_Size, Block_Size))
                landcover_output(img_lcmap_merge, tilename, blockname, composite_flag, min_fraction_flag, dst_geotrans, src_proj, tilelevel_folder, record_start_year, record_end_year)    

            iteration += 1
            
            # if all the running task is finished, then write the finish.txt file
            if len(df_task) == 0:
                print('land cover classification finished')
                f = open(finished_txt, 'w')
                f.write(f'{out_step} finished')
                f.close()
                logging.info('write the finished txt')


def read_ancillary_data(rootpath, region, tilename, blockname):
    """
        read the DEM, slope, aspect for the block
        Args:
            tilename
            blockname
        Returns:
            img_dem_block, img_slope_block, img_aspect_block
    """
    filename_dem = join(rootpath, 'data', 'topography', region, 'dem_{}.tif'.format(tilename))
    filename_slope = join(rootpath, 'data', 'topography', region, 'slope_degree_{}.tif'.format(tilename))
    filename_aspect = join(rootpath, 'data', 'topography', region, 'aspect_{}.tif'.format(tilename))
    
    img_dem = gdal_array.LoadFile(filename_dem)
    img_slope = gdal_array.LoadFile(filename_slope)
    img_aspect = gdal_array.LoadFile(filename_aspect)

    if img_dem.shape[0] < 2500 or img_dem.shape[1] < 2500:
        print(f'Padding topography data for {tilename} due to smaller size {img_dem.shape}')
        target_shape = (2500, 2500)
        # Calculate padding (for JAM)
        pad_height = max(0, target_shape[0] - img_dem.shape[0])
        pad_width = max(0, target_shape[1] - img_dem.shape[1])

        # Apply padding (for JAM)
        img_dem = np.pad(img_dem, ((0, pad_height), (0, pad_width)), mode='constant', constant_values=0)
        img_slope = np.pad(img_slope, ((0, pad_height), (0, pad_width)), mode='constant', constant_values=0)
        img_aspect = np.pad(img_aspect, ((0, pad_height), (0, pad_width)), mode='constant', constant_values=0)
        
    row_id_intile = int(blockname[3:7])
    col_id_intile = int(blockname[10:14])
    
    img_dem_block = img_dem[row_id_intile:row_id_intile + Block_Size, col_id_intile:col_id_intile + Block_Size]
    img_slope_block = img_slope[row_id_intile:row_id_intile + Block_Size, col_id_intile:col_id_intile + Block_Size]
    img_aspect_block = img_aspect[row_id_intile:row_id_intile + Block_Size, col_id_intile:col_id_intile + Block_Size]
    return img_dem_block, img_slope_block, img_aspect_block


def landcover_output(img_lcmap_fill, tilename, blockname, composite_flag, min_fraction_flag, src_geotrans, src_proj, output_path, record_start_year, record_end_year):
    """
        output the land cover map
        Args:
            img_lcmap_fill: the seamless land cover map
            tilename: tile name
            src_proj: the proj info
            src_geotrans: geolocation info
            output_path: the folder to save the classification results

        Returns:
            img_lcmap_fill: the seamless land cover map
    """
    src_geotrans = (src_geotrans[0] + int(blockname[-4:]) * src_geotrans[1],
                    src_geotrans[1],
                    src_geotrans[2],
                    src_geotrans[3] + int(blockname[3: 7]) * src_geotrans[5],
                    src_geotrans[4],
                    src_geotrans[5])

    output_path_lcmap = join(output_path, f'LC_eachyear_{record_start_year}_{record_end_year}')
    # if not os.path.exists(output_path_lcmap):
    os.makedirs(output_path_lcmap, exist_ok=True)

    output_filename = join(output_path_lcmap, f'{tilename}_{blockname}_{composite_flag}_minprop{min_fraction_flag}_lcmap.tif')

    tif_output = gdal.GetDriverByName('GTiff').Create(output_filename, Block_Size, Block_Size,
                                                       record_end_year - record_start_year + 1, gdalconst.GDT_Float32)
    tif_output.SetGeoTransform(src_geotrans)
    tif_output.SetProjection(src_proj)

    for year_id in range(0, record_end_year - record_start_year + 1):
        img_output_eachyear = img_lcmap_fill[year_id, :, :].copy()
        Band = tif_output.GetRasterBand(year_id + 1)
        Band.WriteArray(img_output_eachyear)

    tif_output = None


def landcover_prob_output(img_lcprob, tilename, blockname, composite_flag, min_fraction_flag, src_geotrans, src_proj, output_path, record_start_year, record_end_year):
    """
        output the land cover map
        Args:
            img_lcmap_fill: the seamless land cover map
            tilename: tile name
            src_proj: the proj info
            src_geotrans: geolocation info
            output_path: the folder to save the classification results

        Returns:
            img_lcmap_fill: the seamless land cover map
    """
    src_geotrans = (src_geotrans[0] + int(blockname[-4:]) * src_geotrans[1],
                    src_geotrans[1],
                    src_geotrans[2],
                    src_geotrans[3] + int(blockname[3: 7]) * src_geotrans[5],
                    src_geotrans[4],
                    src_geotrans[5])

    output_path_lcmap = join(output_path, f'LC_eachyear_{record_start_year}_{record_end_year}')
    # if not os.path.exists(output_path_lcmap):
    os.makedirs(output_path_lcmap, exist_ok=True)

    output_filename = join(output_path_lcmap, f'{tilename}_{blockname}_{composite_flag}_minprop{min_fraction_flag}_lcprob.tif')

    tif_output = gdal.GetDriverByName('GTiff').Create(output_filename, Block_Size, Block_Size,
                                                       record_end_year - record_start_year + 1, gdalconst.GDT_Float32)
    tif_output.SetGeoTransform(src_geotrans)
    tif_output.SetProjection(src_proj)

    for year_id in range(0, record_end_year - record_start_year + 1):
        img_output_eachyear = img_lcprob[year_id, :, :].copy()
        Band = tif_output.GetRasterBand(year_id + 1)
        Band.WriteArray(img_output_eachyear)

    tif_output = None


def landcover_fill(img_lcmap_output):
    """
        fill the land cover gap in the time series to ensure the consistent land cover map from 1984 to 2025,
        first using the bfill, then using the ffill
        Args:
            img_lcmap_output: land cover map classified from the COLD rec_cg file
        Returns:
            img_lcmap_fill: the seamless land cover map
    """
    if np.isnan(img_lcmap_output).all():
        img_lcmap_output[img_lcmap_output == np.nan] = 0
        return img_lcmap_output

    MIN_LC = int(np.nanmin(img_lcmap_output))
    MAX_LC = int(np.nanmax(img_lcmap_output))

    img_lcmap_fill = img_lcmap_output.copy()

    col_count = np.shape(img_lcmap_fill)[-1]

    masknan = (img_lcmap_fill > MAX_LC) | (img_lcmap_fill < MIN_LC)
    img_lcmap_fill[masknan] = np.nan

    for col_id in range(0, col_count):
        df_temp = pd.DataFrame(img_lcmap_fill[:, :, col_id])
        if np.isnan(df_temp).all().all():
            pass
        else:
            if np.isnan(df_temp).any().any():
                img_lcmap_fill[:, :, col_id] = df_temp.fillna(method='bfill')
                img_lcmap_fill[:, :, col_id] = df_temp.fillna(method='ffill')
    
    return img_lcmap_fill


def img_lcmap_block_acquire(output_path, tilename, blockname, min_fraction_flag, record_start_year, record_end_year):
    """
        generate the land cover map from the output json file
        Args:
            output_path: the root output folder
            tilename
            blockname
        Returns:
            img_output_lcmap: the generated land cover map
    """
    img_output_lcmap = np.zeros((len(np.arange(record_start_year, record_end_year + 1)), Block_Size, Block_Size), dtype=np.float32) + 9999.0
    img_output_prob = np.zeros((len(np.arange(record_start_year, record_end_year + 1)), Block_Size, Block_Size), dtype=np.float32) + 9999.0

    filename_json = join(output_path, 'json_file', f'{tilename}_{blockname}_{min_fraction_flag}_LC.json')
    if not os.path.exists(filename_json):
        img_output_lcmap[img_output_lcmap == 9999.0] = np.nan
        return img_output_lcmap
    else:
        with open(filename_json) as f:
            data = js.load(f)
        df_predict_each_rec_cg = pd.read_json(data).sort_index()
        array_t_start = df_predict_each_rec_cg['t_start']
        array_t_end = df_predict_each_rec_cg['t_end']
        array_pos = df_predict_each_rec_cg['pos'] - 1
        array_LC = df_predict_each_rec_cg['predict_landcover']
        array_prob = df_predict_each_rec_cg['pf_prob']
        for seg_id in range(0, len(df_predict_each_rec_cg)):
            row_id_image, col_id_image = int(array_pos[seg_id] // Block_Size), array_pos[seg_id] % Block_Size

            start_year = datenum_to_datetime(array_t_start[seg_id]).year
            end_year = datenum_to_datetime(array_t_end[seg_id]).year

            if start_year < record_start_year:
                if end_year < record_start_year:
                    pass
                elif (end_year >= record_start_year) & (end_year < record_end_year):
                    img_output_lcmap[0:end_year - record_start_year + 1, row_id_image, col_id_image] = array_LC[seg_id]
                    img_output_prob[0:end_year - record_start_year + 1, row_id_image, col_id_image] = array_prob[seg_id]
                else:
                    img_output_lcmap[:, row_id_image, col_id_image] = array_LC[seg_id]
                    img_output_prob[:, row_id_image, col_id_image] = array_prob[seg_id]
            elif (start_year >= record_start_year) & (start_year <= record_end_year):
                if end_year >= record_end_year:
                    img_output_lcmap[start_year - record_start_year::, row_id_image, col_id_image] = array_LC[seg_id]
                    img_output_prob[start_year - record_start_year::, row_id_image, col_id_image] = array_prob[seg_id]
                else:
                    img_output_lcmap[start_year - record_start_year:end_year - record_start_year + 1, row_id_image, col_id_image] = array_LC[seg_id]
                    img_output_prob[start_year - record_start_year:end_year - record_start_year + 1, row_id_image, col_id_image] = array_prob[seg_id]
            else:
                pass
        img_output_lcmap[img_output_lcmap == 9999.0] = np.nan

    return img_output_lcmap, img_output_prob


def get_all_task(rootpath, region, composite_type):
    """
        get all the task block for running

        Returns:
            df: The dataframe containing the tile name and block name for all COLD reccg blocks
    """

    try:
        path = join(rootpath, 'data', 'ARD_block', region)
        list_tilename = os.listdir(path)

    except:
        path = join(rootpath, 'data', 'single_path', region)
        list_tilename = [tilename[:-4] for tilename in os.listdir(path)]
    
    data = []    
    for tilename in list_tilename:
        list_filename_cold_reccg = glob.glob(join(rootpath, 'results', region, f'COLD_output_{composite_type}_prob0.95_conse4_1982to2025', tilename, '*.npy'))
        
        for filename_cold in list_filename_cold_reccg:
            blockname = os.path.split(filename_cold)[-1][0:14]
            data.append({'tilename': tilename, 'blockname': blockname})
    
    df = pd.DataFrame(data)
    df['rank'] = range(len(df))
    
    return df


def get_finished_task(output_rootpath, record_start_year, record_end_year, min_fraction_flag):
    """
        get the blocks that has been finished
    Args:
        landcover_version:
    Returns:
        df: The dataframe containing the tile name and block name for the finished blocks
    """

    list_finished_tile = os.listdir(output_rootpath)
    
    data = []    
    for tilename in list_finished_tile:
        list_filename_landcover = glob.glob(join(output_rootpath, tilename, f'LC_eachyear_{record_start_year}_{record_end_year}', f'*minprop{min_fraction_flag}*.tif'))
        
        for filename_landcover in list_filename_landcover:
            blockname = os.path.split(filename_landcover)[-1][7:21]
            min_fraction = min_fraction_flag
            if os.path.getsize(filename_landcover) > 0:
                data.append({'tilename': tilename, 'blockname': blockname, 'min_fraction': min_fraction})
                
    if len(data) == 0:
        print("No finished tasks found.")
        return pd.DataFrame(columns=['rank', 'tilename', 'blockname', 'min_fraction'])
    
    df = pd.DataFrame(data)
    df['rank'] = range(len(df))
    print('number of finished block is {}'.format(len(df)))

    return df


def get_task_block(df_all_block, df_finished_block, min_fraction_flag):
    """
        get the block info for running, i.e., exclude the finished blocks from all blocks

        Args:
            df_all_block: dataframe containing the information of all blocks
            df_finished_block: dataframe containing the information of finished blocks
            min_fraction_flag: the minimum fraction flag for filtering blocks
        Returns:
            The dataframe containing the tile name and block name for task blocks (waiting for running)
    """

    df_running = pd.DataFrame(columns=['rank', 'tilename', 'blockname', 'min_fraction'])

    rank_id = 0
    for i_rank in range(0, len(df_all_block)):
        tilename = df_all_block.loc[i_rank, 'tilename']
        blockname = df_all_block.loc[i_rank, 'blockname']

        mask_tilename = df_finished_block['tilename'].values == tilename
        mask_blockname = df_finished_block['blockname'].values == blockname

        if np.count_nonzero(mask_tilename & mask_blockname) == 1:
            pass
        else:
            df_running.loc[rank_id, 'rank'] = rank_id
            df_running.loc[rank_id, 'tilename'] = tilename
            df_running.loc[rank_id, 'blockname'] = blockname
            df_running.loc[rank_id, 'min_fraction'] = min_fraction_flag
            rank_id += 1
    print('number of task block is {}'.format(len(df_running)))

    return df_running


def mosaic_land_cover_map(rootpath, region, output_rootpath, list_year, record_start_year, record_end_year, composite_flag, min_fraction_flag):
    """
        read the land cover block and mosaic for the whole study area
        This function needs to be modified based on your own study sites

        Args:
            landcover_version
        Returns:
            the img array for the whole study area
    """
    try:
        path = join(rootpath, 'data', 'ARD_block', region)
        list_tilename = [tilename for tilename in os.listdir(path)]
    except:
        path = join(rootpath, 'data', 'single_path', region)
        list_tilename = [tilename[:-4] for tilename in os.listdir(path)]
        
    ref_tif = join(rootpath, 'data', 'single_path', f'{region}_reference.tif')
    dataset = gdal.Open(ref_tif)
    n_col = dataset.RasterXSize
    n_row = dataset.RasterYSize
    
    img_lcmap = np.zeros((len(list_year), n_row, n_col), dtype=np.int8)  # change the shape information based on your own study sites
    for i_tile in range(len(list_tilename)):
        tilename = list_tilename[i_tile]

        list_tif_file = glob.glob(join(output_rootpath, tilename, f'LC_eachyear_{record_start_year}_{record_end_year}', f'*minprop{min_fraction_flag}*.tif'))        

        if len(list_tif_file) == 0 or list_tif_file == []:
            AssertionError('No land cover map found for tile {}'.format(tilename))
        for i_file, img_filename in enumerate(list_tif_file):
            blockname = os.path.split(img_filename)[-1][7:21]
            row_id_block = int(blockname[3:7])
            col_id_block = int(blockname[10:14])
            h_tile = int(tilename[1:3])
            v_tile = int(tilename[4:6])
            n_row_start = NRow*v_tile+row_id_block
            n_col_start = NCol*h_tile+col_id_block
            img_lcmap[:, n_row_start:n_row_start + Block_Size, n_col_start:n_col_start + Block_Size] = gdal_array.LoadFile(img_filename)

    return img_lcmap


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


def mosaic_output(out_filename, src_geotrans, dst_proj, img_lcmap):
    """
        output the mosaic land cover map
        Args:
            landcover_version:
            src_proj: the proj info
            src_geotrans: geolocation info
            img_lcmap: the land cover map
            year:
        Returns:
    """

    ncols, nrows = np.shape(img_lcmap)[1], np.shape(img_lcmap)[0]
    tif_sat_temp = gdal.GetDriverByName('GTiff').Create(out_filename, ncols, nrows, 1, gdalconst.GDT_Byte, options=['COMPRESS=LZW'])
    tif_sat_temp.SetGeoTransform(src_geotrans)
    tif_sat_temp.SetProjection(dst_proj)

    Band = tif_sat_temp.GetRasterBand(1)
    Band.WriteArray(img_lcmap)

    del tif_sat_temp
    
    return out_filename


def get_projection_info(rootpath, region, tilename):
    """
    getting the projection info from the shapefile, including: (1) the proj info; (2) geo_trans
    Args:
        tilename
    Returns:
        src_geotrans: geolocation info
        src_proj: the proj info
    """

    filename_shp_ref = join(rootpath, 'data', 'tile_grid', region, 'individual_grid', '{}.shp'.format(tilename))

    shp_ref = fiona.open(filename_shp_ref)
    bounds = shp_ref.bounds

    src_proj = 'PROJCS["Albers_Conic_Equal_Area",GEOGCS["WGS 84",DATUM["WGS_1984",' \
               'SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],' \
               'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Albers_Conic_Equal_Area"],' \
               'PARAMETER["latitude_of_center",23],PARAMETER["longitude_of_center",-96],PARAMETER["standard_parallel_1",29.5],' \
               'PARAMETER["standard_parallel_2",45.5],PARAMETER["false_easting",0],PARAMETER["false_northing",0],' \
               'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH]]'
    src_geotrans = (bounds[0], 30, 0, bounds[3], 0, -30)

    return src_geotrans, src_proj


def read_cold_reccg(filename_cold_results):
    """
        read the COLD rec_cg file
        Invalid values needs to be filtered
    Args:
        filename_cold_results:

    Returns:

    """
    try:
        cold_block = np.load(join(filename_cold_results))
    except Exception as e:
        print(e)
        return None
    
    x_trainingdata = prepare_xdata(cold_block)
    # the original rec_cg could contain NaN, inf, -inf value, those rec_cg should be filtered
    mask_valid = np.ones(len(cold_block), dtype=bool)
    mask_valid[np.unique(np.where(np.isnan(x_trainingdata))[0])] = False

    cold_block = cold_block[mask_valid]
    return cold_block


def prepare_xdata(cold_reccg):
    """
        extract the predictor variables from COLD reccg file
        Args:
            cold_reccg: COLD rec_cg file
        Returns:
            x_data: the prepared x data
    """
    
    array_t_start = cold_reccg['t_start']
    array_t_end = cold_reccg['t_end']

    array_a0 = cold_reccg['coefs'][:, :, 0]
    array_c1 = cold_reccg['coefs'][:, :, 1] / 10000
    array_central_surfaceref = array_a0 + array_c1 * 0.5 * (np.tile(array_t_start, (7, 1)).T + np.tile(array_t_end, (7, 1)).T)

    array_harmonic = cold_reccg['coefs'][:, :, 2:8].reshape(len(cold_reccg), 42)
    array_rmse = cold_reccg['rmse']

    x_data = np.concatenate((array_central_surfaceref.T, array_c1.T, array_harmonic.T, array_rmse.T)).T # (251407, 63)

    return x_data


def land_cover_classification(rf_classifier, cold_block, img_dem_block, img_slope_block, img_aspect_block, post_processing_flag,
                              output_path, tilename, blockname, min_fraction_flag):
    
    if len(cold_block) == 0:
        print('no available valid data for tile: {} block: {}'.format(tilename, blockname))

    else:
        # prepare the predictor variables for classification
        x_trainingdata_withdem = prepare_xdata_with_ancillary(cold_block, img_dem_block, img_slope_block, img_aspect_block)
    
        # In JAM, inf error occurs.
        x_trainingdata_withdem[x_trainingdata_withdem == np.inf] = 0        
        
        y_prediction = rf_classifier.predict(x_trainingdata_withdem)  # predict the land cover using random forest
        y_prediction_prob = rf_classifier.predict_proba(x_trainingdata_withdem)  # get the prediction probability

        classes = rf_classifier.classes_
        idx_pf = np.where(np.isin(classes, [2, 3]))[0]
        pf_prob = y_prediction_prob[:, idx_pf].sum(axis=1)

        has_zero = (y_prediction == 0).any()
        if has_zero:
            print('Warning: zero class predicted in tile: {} block: {}'.format(tilename, blockname))
        
        # refine the classification results
        array_pos = cold_block['pos']        
        array_t_start = cold_block['t_start']
        array_t_end = cold_block['t_end']

        for pos_id in range(1, Block_Size * Block_Size + 1):            
            if np.count_nonzero(array_pos == pos_id) <= 0: # 1--> 0
                pass
            else:
                # location_pos = np.where(array_pos == pos_id)[0]
                # location_t_start = array_t_start[array_pos == pos_id]
                # location_t_end = array_t_end[array_pos == pos_id]

                # post-process the classification results output by random forest
                if post_processing_flag == 0:
                    pass
                else:
                    # y_prediction = post_processing(y_prediction, y_prediction_prob, location_pos, location_t_end, location_t_start)
                    y_prediction = post_processing(y_prediction, y_prediction_prob, cold_block, pos_id, rule_specific_year=2000)
        
        # prepare the dataset to output the classification results
        array_pos = cold_block['pos']
        array_LC = y_prediction
        df_predict_each_rec_cg = pd.DataFrame(columns=['t_start', 't_end', 'pos', 'predict_landcover', 'pf_prob'], index=np.arange(0, len(cold_block)))
        df_predict_each_rec_cg['t_start'] = array_t_start
        df_predict_each_rec_cg['t_end'] = array_t_end
        df_predict_each_rec_cg['pos'] = array_pos
        df_predict_each_rec_cg['predict_landcover'] = array_LC
        df_predict_each_rec_cg['pf_prob'] = pf_prob

        # output the classification results, stored by segments, not image
        output_json = join(output_path, 'json_file')
        if not exists(output_json):
            os.makedirs(output_json, exist_ok=True)

        output_filename_eachblock = join(output_json, f'{tilename}_{blockname}_{min_fraction_flag}_LC.json')
        logging.info(f'output the classification results for {output_filename_eachblock}')

        with open(output_filename_eachblock, 'w') as f:
            js.dump(df_predict_each_rec_cg.to_json(), f)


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


def post_processing(y_prediction, y_prediction_prob, cold_block, pos_id, rule_specific_year=2000):
    """
        post-processing the classification results output by random forest.
        Rules includes:
        (1) primary forest rule after 2000: correct the primary forest when change is detected
        (2) process the last temporal segment
    """

    array_t_start = cold_block['t_start']
    array_t_end = cold_block['t_end']
    array_pos = cold_block['pos']

    location_pos = np.where(array_pos == pos_id)[0]
    location_t_start = array_t_start[array_pos == pos_id]  # the location of t_start in the rec_cg
    location_t_end = array_t_end[array_pos == pos_id]  # the location of t_end in the rec_cg

    for i_loc_pos in range(0, len(location_pos)):
        if (i_loc_pos != 0) & (location_t_end[i_loc_pos - 1] > (datetime_to_datenum(datetime(year=rule_specific_year, month=1, day=1)))):
            # if the segment is not the first segment and the end of previous segment is after 2000, make the primary forest correction
            if (y_prediction[location_pos[i_loc_pos - 1]] in [2, 3]):  # if the previous segment is primary forest, using the NBR threshold
                # get the 1-year NBR of the end of previous segment
                t_end_before = location_t_end[i_loc_pos - 1]
                time_series_before = np.arange(t_end_before - 365, t_end_before)

                ccd_coefs_before = cold_block['coefs'][location_pos[i_loc_pos - 1]]

                nir_ts_before = standard_CCD(time_series_before, ccd_coefs_before[3, :])
                swir2_ts_before = standard_CCD(time_series_before, ccd_coefs_before[5, :])

                nbr_before = (nir_ts_before - swir2_ts_before) / (nir_ts_before + swir2_ts_before)

                # get the 1-year NBR of the beginning of afterward segment
                t_start_after = location_t_start[i_loc_pos]
                time_series_after = np.arange(t_start_after, t_start_after + 365)

                ccd_coefs_after = cold_block['coefs'][location_pos[i_loc_pos]]

                nir_ts_after = standard_CCD(time_series_after, ccd_coefs_after[3, :])
                swir2_ts_after = standard_CCD(time_series_after, ccd_coefs_after[5, :])

                nbr_after = (nir_ts_after - swir2_ts_after) / (nir_ts_after + swir2_ts_after)

                if np.abs((np.nanmax(nbr_after) - np.nanmax(nbr_before))) <= 0.05: 
                    # if the delta NBR change <= 0.05, do not change the PF classification
                    # this is resilient disturbance
                    y_prediction[location_pos[i_loc_pos]] = y_prediction[location_pos[i_loc_pos - 1]]
                else:
                    # this is non-resilient disturbance
                    if (y_prediction[location_pos[i_loc_pos]] in [2, 3]):
                        # if the current segment is primary forest, this includes two cases:
                        # (1) the current segment is classified as PF; (2) the current segment is corrected due to the mild NBR change
                        # if break is over NBR threshold, correct the current PF to the Other
                        y_prediction[location_pos[i_loc_pos]] = 1
                        # prob_list_LC = y_prediction_prob[location_pos[i_loc_pos]]  # get the probability of each land cover generated by random forest
                        # position_second_prob = heapq.nlargest(2, np.arange(len(prob_list_LC)), key=prob_list_LC.__getitem__)[-1] + 1  # the land cover with second high probability

                        # if position_second_prob in [2]:
                        #     # if the first probability is primary wet or dry forest and the second probability is primary dry or wet forest, then use the third probability
                        #     position_second_prob = heapq.nlargest(3, np.arange(len(prob_list_LC)), key=prob_list_LC.__getitem__)[-1] + 1

            else:
                # if the previous segment is not PF and the current segment is PF, correct the current PF to the second possible one
                if (y_prediction[location_pos[i_loc_pos]] in [2, 3]):
                    # if the current segment is primary forest, this includes two cases:
                    # (1) the current segment is classified as PF; (2) the current segment is corrected due to the mild NBR change
                    # prob_list_LC = y_prediction_prob[location_pos[i_loc_pos]]  # get the probability of each land cover generated by random forest
                    # position_second_prob = heapq.nlargest(2, np.arange(len(prob_list_LC)), key=prob_list_LC.__getitem__)[-1] + 1  # the land cover with second high probability

                    # if position_second_prob in [2]:  # if the first probability is primary wet or dry, the second probability cannot be primary dry or wet
                        # position_second_prob = heapq.nlargest(3, np.arange(len(prob_list_LC)), key=prob_list_LC.__getitem__)[-1] + 1  # the land cover with third high probability
                    y_prediction[location_pos[i_loc_pos]] = 1 # change to Other

    for i_loc_pos in range(len(location_pos) - 1, len(location_pos)):
        # (3) rule for post-processing the last segment, if the last segment is not the change from primary forest and last segment starts from 2022,
        # no land cover change will be made
        # This is because the last segment is too short to get the stable COLD fitting curve for classification
        if (y_prediction[location_pos[i_loc_pos - 1]] in [2, 3]):
            pass
        elif location_t_start[i_loc_pos] >= (datetime_to_datenum(datetime(year=2025, month=1, day=1))):
            y_prediction[location_pos[i_loc_pos]] = y_prediction[location_pos[i_loc_pos - 1]]

    return y_prediction


def datetime_to_datenum(dt):
    """convert the datetime to datenum

    Args:
        dt: input datetime
    Returns:
        datenum
    """
    python_datenum = dt.toordinal()
    return python_datenum


def datenum_to_datetime(datenum):
    """
        convert the datenum to datetime
    """
    python_datetime = datetime.fromordinal(int(datenum))
    return python_datetime


def mmu_erosion_process(img_lc, cross=np.ones((3, 3)), connection_structure=generate_binary_structure(2, 2)):
    """
        Define the Minimum Mapping Unit (MMU) for the primary forest pixels

        The PF clusters need to have the structure of 3X3 to be considered as the primary forest

        Args:
            img_lc: the land cover map
            cross: the structure of the erosion process, default is 3X3
            connection_structure: the structure of the connected pixels, default is 8-connected
    """

    pf_mask = (img_lc == 2) # extract the primary forest mask

    img_core_pf = erosion(pf_mask, cross)  # get the PF pixels that has the 5X5 core area

    # using scipy.ndimage.label to get the clustered primary forest
    img_labelled_cluster, num_features = label(pf_mask, structure=connection_structure)  # get the primary forest cluster with each cluster labelled

    label_cluster_with_core_pf = img_labelled_cluster[img_core_pf]  # get the labels of clusters which contain the core primary forest structure

    mask_cluster_with_core_pf = np.isin(img_labelled_cluster, label_cluster_with_core_pf)  # mask to get the PF clusters contain the core PF structure

    img_lc_filter = img_lc.copy()
    img_lc_filter[(pf_mask) & (~mask_cluster_with_core_pf)] = 1  # convert the PF clusters that don't contain the core PF structure into SF

    return img_lc_filter


def add_pyramids_color(filename_tif, PDF_flag, list_overview=None):
    """
        add pyramids and color table in the tif file
    """

    if list_overview is None:
        list_overview = [2, 4, 8, 16, 32, 64]

    if PDF_flag:
        colors = np.array([np.array([255, 255, 255, 255]),    # Ocean
                np.array([179, 175, 164, 255]),    # Other                  
                np.array([29, 101, 51, 255]),      # Primary wet forest
                np.array([104, 171, 95, 255])      # Primary dry forest
                ])
    else:
        colors = np.array([np.array([255, 255, 255, 255]),    # Ocean
                        np.array([179, 175, 164, 255]),     # Other                      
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


def prepare_xdata_with_ancillary(cold_reccg, img_dem_block, img_slope_block, img_aspect_block):
    """
        prepare the predictor variables incorporating COLD coefficient and topography information (elevation, slope, and aspect information)
        The structure of the predictor variables includes
        (1) central overall surface reflectance of the temporal segment
        (2) slope
        (3) harmonic coefficient
        (4) RMSE
        (5) elevation, slope, aspect

        Args:
            cold_reccg
            img_dem_block
            img_slope_block
            img_aspect_block
        Returns:
            x_data
    """
    cold_reccg.sort(order="pos")
    array_t_start = cold_reccg['t_start']
    array_t_end = cold_reccg['t_end']
    array_a0 = cold_reccg['coefs'][:, :, 0]
    array_c1 = cold_reccg['coefs'][:, :, 1] / 10000
    array_central_surfaceref = array_a0 + array_c1 * 0.5 * (np.tile(array_t_start, (7, 1)).T + np.tile(array_t_end, (7, 1)).T)
    
    array_harmonic = cold_reccg['coefs'][:, :, 2:8].reshape(len(cold_reccg), 42)
    array_rmse = cold_reccg['rmse']

    array_pos = cold_reccg['pos'] - 1
    array_col_id_inblock = array_pos % Block_Size
    array_row_id_inblock = (array_pos - array_col_id_inblock) // Block_Size
    
    array_dem = img_dem_block[array_row_id_inblock, array_col_id_inblock]
    array_dem = array_dem.reshape(len(array_dem), 1)

    array_slope = img_slope_block[array_row_id_inblock, array_col_id_inblock]
    array_slope = array_slope.reshape(len(array_slope), 1)

    array_aspect = img_aspect_block[array_row_id_inblock, array_col_id_inblock]
    array_aspect = array_aspect.reshape(len(array_aspect), 1)

    x_data = np.concatenate((array_central_surfaceref.T, array_c1.T, array_harmonic.T, array_rmse.T,
                                array_dem.T, array_slope.T, array_aspect.T)).T
    return x_data


def mosaic_output_prob(out_filename, src_geotrans, dst_proj, img_prob, scale=10000):
    """
    save PF probability as int16
    """
    ncols, nrows = np.shape(img_prob)[1], np.shape(img_prob)[0]

    img_prob_scaled = img_prob.copy()
    valid = ~np.isnan(img_prob_scaled) & (img_prob_scaled != 9999.0)
    img_prob_scaled[valid] = img_prob_scaled[valid] * scale
    img_prob_scaled[~valid] = -1  # nodata
    img_prob_scaled = img_prob_scaled.astype(np.int16)

    tif_sat_temp = gdal.GetDriverByName('GTiff').Create(
        out_filename, ncols, nrows, 1, gdalconst.GDT_Int16, options=['COMPRESS=LZW']
    )
    tif_sat_temp.SetGeoTransform(src_geotrans)
    tif_sat_temp.SetProjection(dst_proj)

    Band = tif_sat_temp.GetRasterBand(1)
    Band.SetNoDataValue(-1)
    Band.WriteArray(img_prob_scaled)

    del tif_sat_temp
    return out_filename

if __name__ == "__main__":
    main()

