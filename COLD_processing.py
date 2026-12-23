"""
Author: Ji Won Suh
    example of running pycold for one Block (250 * 250) size
    Major steps include:
    1. preprare the dateset --> "cold_data_prepare" function
        1.1 sort the filename
        1.2 remove the redundant files
        1.3 read the dataset
    2. running the pycold --> "cold_running" function
    3. output the COLD running results 
    
    running time is about 4 minite 20 seconds for one Block 
"""    

import numpy as np
import os, time
from os.path import join
import glob
import pandas as pd
from datetime import datetime
from pycold import cold_detect
from osgeo import gdal_array
import logging
import scriptconfig as scfg
from pathlib import Path
import datetime as dt
from scipy.stats import chi2
import random
import gc
import fnmatch

gc.collect()

random.seed(42)
NBands, NRow, NCol = 8, 2500, 2500
Block_Size = 250

class COLDrunning(scfg.DataConfig):
    """
    The docstring will be the description in the CLI help
    """
    rank = scfg.Value(None, help='number of rank')
    n_cores = scfg.Value(None, help='number of cores')
    root_path = scfg.Value(None, type=str, help='root path')
    prob = scfg.Value(0.99, help='change probability, default = 0.99')
    conse = scfg.Value(6, help='consequtive number, default = 6')
    backward = scfg.Value(False, help='running COLD backward, default is False (forward COLD)')
    region = scfg.Value(None, help='region such as PRI, CUBA')
    anomaly = scfg.Value(True, help='Lansat anomaly period, default is True')
    composite_type = scfg.Value('GreedyMaxMin6', help='Type of composite, choice: AdaptiveComposite, SimpleMonthlyComposite, NoComposite')
    Tier2 = scfg.Value(False, help='flag for using Tier2 data, default is False')
    start_date = scfg.Value('1982-01-01', type=str, help='Start date in the format "YYYY-MM-DD"')
    end_date = scfg.Value('2025-12-31', type=str, help='Last date in the format "YYYY-MM-DD"')

    """
    Command line example
    python3 COLD_processing.py  \
        --rank=1 \
        --n_cores=1 \
        --root_path=$ROOT_PATH \
        --region='JAM' \
        --composite_type='GreedyMaxMin6' \
        --start_date='1982-01-01' \
        --end_date='2025-12-31' \
        --Tier2=False
    """

# @profile    
def main(cmdline=1, **kwargs):
    config = COLDrunning.cli(cmdline=cmdline, data=kwargs, strict=True)
    print(config)
    rank = config['rank']
    n_cores = config['n_cores']
    rootpath = Path(config['root_path'])
    prob = config['prob']
    conse = config['conse']
    backward = config['backward']
    region = config['region']
    composite_type = config['composite_type']
    start_date = config['start_date']
    end_date = config['end_date']
    Tier2 = config['Tier2']   
    
    starttime = time.perf_counter()
    
    # Define output folder
    if backward:
        output_foldername = f'COLD_output_{composite_type}_prob{prob}_conse{conse}_back'
    else:
        output_foldername = f'COLD_output_{composite_type}_prob{prob}_conse{conse}_{start_date[:4]}to{end_date[:4]}'
    if Tier2:        
        output_rootfolder = join(rootpath, 'results', region, f'{output_foldername}_T2') 
    else:
        output_rootfolder = join(rootpath, 'results', region, output_foldername)
        
    os.makedirs(output_rootfolder, exist_ok=True)

    # Check whether COLD result already exists) 
    output_txt = join(output_rootfolder, 'COLD_running_finished.txt')

    iteration_flag = 0
    while os.path.exists(output_txt) != True:
        df_all_block = get_all_block(region, rootpath) # Get dataframe of all blocks in ARD
        df_finish_block = get_finished_block(output_rootfolder) # Search already finished ARD list
        df_task = get_task_block(df_all_block, df_finish_block) # Define remaining ARD tile to run COLD
        count_block = len(df_task)
        logging.info('rank: {}, block number: {}'.format(rank, count_block))

        if (count_block == 0):
            print('all blocks have finished')
            f = open(output_txt, 'w')
            f.write('COLD running all blocks finished')
            f.close()
            logging.info('{} all cold running finished'.format(rank))

        elif iteration_flag > 50:
            return

        else:
            # parallel running
            each_core_block = int(np.ceil(count_block / n_cores))
            
            for i in range(0, each_core_block):
                start_block = time.time()
                new_rank = rank - 1 + i * n_cores
                if new_rank > count_block - 1:  # means that all folder has been processed
                    print('this is the last running task')
                else:
                    tilename = df_task.loc[new_rank, 'tilename']
                    blockname = df_task.loc[new_rank, 'blockname']
                    
                    outputfilename = join(output_rootfolder, tilename, blockname + '_reccg.npy')
                    if not os.path.exists(outputfilename):
                        img_wrsid = gdal_array.LoadFile(join(rootpath, 'data', 'single_path', region, f'{tilename}.tif'))
                        
                        print('tilename: {}, blockname:{}'.format(tilename, blockname))
                        logging.info('rank {}: COLD running start: tilename: {}, blockname:{}'.format(rank, tilename, blockname))
                        block_path = join(rootpath, 'data', 'ARD_block', region, tilename, blockname)

                        # get npy file list (due to quality issue, T2 data from LT05 & LE07 are not used)
                        if Tier2:
                            list_filename = get_filtered_filenames(block_path, Tier2)
                        else:
                            list_filename = get_filtered_filenames(block_path, Tier2)
                        
                        # Extract observation dates from filenames
                        obs_times = [os.path.split(filename)[-1][17:25] for filename in list_filename]
                        
                        # Convert observation dates to datetime objects
                        obs_times = [pd.to_datetime(obs_date, format='%Y%m%d') for obs_date in obs_times]
                        
                        # Convert datetime objects to datenum using datetime_to_datenum
                        obs_datenums = [datetime_to_datenum(obs_time, backward) for obs_time in obs_times]
                        
                        # Get sorted indices based on datenum values
                        sorted_indices = sorted(range(len(obs_datenums)), key=lambda x: obs_datenums[x])
                        
                        # Sort filenames based on the sorted indices
                        list_filename = [list_filename[i] for i in sorted_indices]
                        
                        # # Remove redundancy filename based on QA band (priority: large number of clear observations)
                        list_filename = redundancy_filename_remove(list_filename)                        
                        # preparing the data for COLD
                        df_cold = stacking_data_prepare(list_filename, backward)
                        df_cold.set_index('pathid', inplace=True)
                        
                        # running COLD
                        if "GreedyMaxMin" in composite_type:
                            try:
                                # Extract the number from the composite type string
                                composite_N = int(composite_type.replace("GreedyMaxMin", ""))
                                cold_result = cold_running_greedy(df_cold, blockname, img_wrsid, conse, prob, composite_N)
                            except Exception as e:
                                print(e)
                                cold_result = np.zeros((Block_Size * Block_Size, ), dtype=np.int16)
                                
                            if len(cold_result) == 0:
                                cold_result = np.zeros((Block_Size * Block_Size, ), dtype=np.int16)
                        
                        else:
                            try:
                                cold_result = cold_running_nocomposite(df_cold, blockname, img_wrsid, conse, prob)
                            except Exception as e:
                                cold_result = np.zeros((Block_Size * Block_Size, ), dtype=np.int16)                        
                            
                            if len(cold_result) == 0:
                                cold_result = np.zeros((Block_Size * Block_Size, ), dtype=np.int16)
                        
                        # save COLD result as numpy array
                        cold_output(cold_result, output_rootfolder, tilename, blockname)
                        
                        gc.collect()
                        logging.info('rank {}: COLD running end: tilename: {}, blockname:{}'.format(rank, tilename, blockname))
                        
        iteration_flag += 1
        
    endtime = time.perf_counter()
    print(rank, 'running time is', endtime - starttime)


def datetime_to_datenum(dt, backward):
    """convert the datetime to datenum

    Args:
        dt: input datetime
    Returns:
        datenum
    """
    if backward:
        python_datenum = -abs(dt.toordinal())
    else:
        python_datenum = dt.toordinal()
    return python_datenum


def filename_sort(list_filename, backward):
    """
    Sort the filenames based on the observation date.
    Args:
        list_filename: The input list of filenames.
        backward: A boolean flag indicating whether to reverse the order of dates.
    Returns:
        The sorted list of filenames.
    """
    # Extract observation dates from filenames
    obs_times = [os.path.split(filename)[-1][17:25] for filename in list_filename]
    
    # Convert observation dates to datetime objects
    obs_times = [pd.to_datetime(obs_date, format='%Y%m%d') for obs_date in obs_times]
    
    # Convert datetime objects to datenum using datetime_to_datenum
    obs_datenums = [datetime_to_datenum(obs_time, backward) for obs_time in obs_times]
    
    # Get sorted indices based on datenum values
    sorted_indices = sorted(range(len(obs_datenums)), key=lambda x: obs_datenums[x])
    
    # Sort filenames based on the sorted indices
    list_filename = [list_filename[i] for i in sorted_indices]
    
    return list_filename


def get_filtered_filenames(block_path, Tier2):
    if Tier2:
        patterns = ['*_02_*.npy']
    patterns = ['LT04*_02_T1_*.npy', 'LT05*_02_T1_*.npy', 'LE07*_02_T1_*.npy', 'LC*_02_*.npy']
    
    all_files = [d for d in os.listdir(block_path)
            if os.path.isfile(os.path.join(block_path, d)) and d.endswith('.npy')]

    filtered_files = []

    for pattern in patterns:
        filtered_files.extend(fnmatch.filter(all_files, pattern))
    
    # Join the block_path to each filtered file
    list_filename = [os.path.join(block_path, f) for f in filtered_files]
    return list_filename


def redundancy_filename_remove(list_filename):
    """
    remove the redundant observations, including two steps:
    (1) remove the image on the same observation dates, but different processing dates, for example, (a) and (c), (b) and (d):
    
    (a) LC09_L2SP_010047_20221113_20230322_02_T1
    (b) LC09_L2SP_010046_20221113_20221115_02_T1
    (c) LC09_L2SP_010047_20221113_20221115_02_T1
    (d) LC09_L2SP_010046_20221113_20230322_02_T1
    
    The older processing images will be removed 
    
    (2) remove the images on the same path but different row for example, '008048_20210506' and '008047_20210506'
    image with less clear land observations (qa==1) is removed
    
    Args:
        list_filename: the input list filename
    Returns:
        the update listfilename with the redundant file name removed
    """
    # Step 1: Remove older processing images
    file_info = []
    for filename in list_filename:
        path_id = os.path.split(filename)[-1][10:13]
        row_id = os.path.split(filename)[-1][13:16]
        obs_date = os.path.split(filename)[-1][17:25]
        process_date = os.path.split(filename)[-1][26:34]
        file_info.append((filename, path_id, row_id, obs_date, process_date))
    
    # Use a dictionary to keep the latest processing date for each (path_id, row_id, obs_date)
    latest_files = {}
    for info in file_info:
        key = (info[1], info[2], info[3])
        if key not in latest_files or int(info[4]) > int(latest_files[key][4]):
            latest_files[key] = info 
    list_filename_process_date_remove = [info[0] for info in latest_files.values()]
    
    # Step 2: Remove images with less clear land observations
    final_files = list_filename_process_date_remove.copy()
    for i in range(1, len(list_filename_process_date_remove)):
        filename_current = list_filename_process_date_remove[i]
        path_id_current = os.path.split(filename_current)[-1][10:13]
        row_id_current = os.path.split(filename_current)[-1][13:16]
        obs_date_current = os.path.split(filename_current)[-1][17:25]

        filename_previous = list_filename_process_date_remove[i - 1]
        path_id_previous = os.path.split(filename_previous)[-1][10:13]
        row_id_previous = os.path.split(filename_previous)[-1][13:16]
        obs_date_previous = os.path.split(filename_previous)[-1][17:25]

        if (path_id_current == path_id_previous) and (row_id_current != row_id_previous) and (obs_date_current == obs_date_previous):
            img_qa_previous = np.load(filename_previous)[7, :, :]
            img_qa_current = np.load(filename_current)[7, :, :]

            if np.count_nonzero(img_qa_previous == 0) < np.count_nonzero(img_qa_current == 0):
                if filename_previous in final_files:
                    final_files.remove(filename_previous)
            else:
                if filename_current in final_files:
                    final_files.remove(filename_current)
    return final_files


# @profile
def stacking_image_acquire(list_filename):
    """
    get the stacking image
    Args:
        list_filename: the input list filename
    Returns:
        stacking image
    """
    img_stacking = np.zeros((len(list_filename), NBands, Block_Size, Block_Size), dtype=np.int16)
    for i_image in range(0, len(list_filename)):
        LT_stacking_eachday = np.load(list_filename[i_image])
        img_stacking[i_image, :, :, :] = LT_stacking_eachday

    return img_stacking


def obs_datenumber_calculate(list_filename, backward):
    """
    return the observation date through the filename
    Args:
        list_filename: the input list filename
    Returns:
        obs datenum
    """

    obs_datenums = []

    for filename in list_filename:
        obs_date = os.path.split(filename)[-1][17:25]        
        obs_time = pd.to_datetime(obs_date, format='%Y%m%d')
        if backward: 
            obs_datenums.append(-abs(obs_time.toordinal()))
        else:
            obs_datenums.append(obs_time.toordinal())
        
    return obs_datenums


def get_path_id(filename):
    return os.path.split(filename)[-1][10:13]


# Efficient version of stacking_data_prepare
# @profile
def stacking_data_prepare(list_filename, backward):
    """
    prepare the data for COLD running based on the preprocessed file name list
    Args:
        list_filename: the input list filename
    Returns:
        the dataframe containing: (1) the path id; (2) the list of file name within the corresponding path;
        (3) the corresponding observation date number (4) the stacking image
    """

    df = pd.DataFrame(columns=['pathid', 'filename', 'obsnum', 'stacking_data'], dtype='object')

    list_pathid = []
    for i_filename, filename in enumerate(list_filename):
        pathid = os.path.split(filename)[-1][10:13]
        list_pathid.append(pathid)

    unique_pathid = list(set(list_pathid))

    if len(unique_pathid) == 1:
        df.loc[0, 'pathid'] = unique_pathid[0]
        df.loc[0, 'filename'] = list_filename
        df.loc[0, 'obsnum'] = obs_datenumber_calculate(list_filename, backward)
        df.loc[0, 'stacking_data'] = stacking_image_acquire(list_filename)
    else:
        df.loc[0, 'pathid'] = 'allpath'
        df.loc[0, 'filename'] = list_filename
        df.loc[0, 'obsnum'] = obs_datenumber_calculate(list_filename, backward)
        df.loc[0, 'stacking_data'] = stacking_image_acquire(list_filename)

        for i_pathid, pathid in enumerate(unique_pathid):

            list_filename_eachpath = []

            for i_filename, filename in enumerate(list_filename):
                path_id_filename = os.path.split(filename)[-1][10:13]
                if path_id_filename == pathid:
                    list_filename_eachpath.append(filename)

            df.loc[i_pathid + 1, 'pathid'] = pathid
            df.loc[i_pathid + 1, 'filename'] = list_filename_eachpath
            df.loc[i_pathid + 1, 'obsnum'] = obs_datenumber_calculate(list_filename_eachpath, backward)
            df.loc[i_pathid + 1, 'stacking_data'] = stacking_image_acquire(list_filename_eachpath)

    return df


def greedy_max_min(selected_doys, candidate_doys, n):
    selected_doys = np.array(selected_doys, dtype=np.int64)
    candidate_doys = np.array(candidate_doys, dtype=np.int64)
    if candidate_doys.size == 0:
        return selected_doys

    # If the total number of days is less than or equal to n, return all
    if selected_doys.size + candidate_doys.size <= n:
        return np.concatenate([selected_doys, candidate_doys])

    # if selected_doys empty, select the median day of year
    if selected_doys.size == 0:
        median_val = np.median(candidate_doys)
        idx = np.argmin(np.abs(candidate_doys - median_val))

        selected_doys = np.array([candidate_doys[idx]], dtype=np.int64)

        # candidate_doys = np.delete(candidate_doys, idx)
        candidate_doys = np.delete(candidate_doys, idx)

    # Selecting obs based on greedy max-min
    while selected_doys.size < n and candidate_doys.size > 0:
        min_dists = np.min(np.abs(candidate_doys[:, None] - selected_doys[None, :]), axis=1)
        idx_best = np.argmax(min_dists)

        selected_doys = np.append(selected_doys, candidate_doys[idx_best])
        candidate_doys = np.delete(candidate_doys, idx_best)

    return selected_doys


def select_pixel_obs(array_obsdatenum, qas, n=6):

    # Extract year
    years = np.array([datetime.fromordinal(int(x)).year for x in array_obsdatenum])
    unique_years = np.unique(years)

    mask = np.zeros_like(array_obsdatenum, dtype=bool)

    for y in unique_years:
        idx_year = np.where(years == y)[0]

        doy_year = array_obsdatenum[idx_year]
        qas_year = qas[idx_year]

        # qa band: 0: clear, 1: water, 2: cloud/shadow, 3: snow/ice, 4: cloud
        idclr = doy_year[(qas_year == 0) | (qas_year == 1)]
        idsn  = doy_year[(qas_year == 3)]
        idcs  = doy_year[(qas_year == 2) | (qas_year == 4)]
        
        selected = np.array([])
        # 1st priority: clear + water
        selected = greedy_max_min(selected, idclr, n)
        if len(selected) >= n:
            pass
        else:
            # 2nd priority: snow/ice
            selected = greedy_max_min(selected, idsn, n)

        if len(selected) < n:
            # 3rd priority: cloud/shadow
            selected = greedy_max_min(selected, idcs, n)

        # Create mask for selected observation dates
        chosen_idx = np.isin(array_obsdatenum, selected)
        mask = mask | chosen_idx

    return mask


def cold_running_greedy(df_cold, blockname, img_wrsid, conse, prob, composite_N):
    """
        running the COLD for each block

        Args:
            df_cold: the dataframe including the path id, the observation number array, the stacking image
            blockname: the blockname for running
            img_wrsid: the WRS file including the singlepath id
            output_foldername: COLD output foldername, which determines the COLD parameter setting
        Returns:
            COLD output rec_cg
    """
    threshold = chi2.ppf(prob, 5)
    
    row_id_block = int(blockname[3:7]) # h00v03 row1750col1000
    col_id_block = int(blockname[10:14])
    
    cold_result = []
    for row_id in range(0, Block_Size):
        for col_id in range(0, Block_Size):            
            pos = row_id * Block_Size + col_id + 1 # pos starts at 1 ~ 62500
            # FIXME: debug
            # if pos == 1:
                            
            row_id_intile = row_id_block + row_id
            col_id_intile = col_id_block + col_id
            singlepathid = '%03d' % (img_wrsid[row_id_intile, col_id_intile])

            if singlepathid not in df_cold.index:
                continue
            
            img_stacking = df_cold.at[singlepathid, 'stacking_data']
            obsdatenum = df_cold.at[singlepathid, 'obsnum']

            array_obsdatenum = np.array(obsdatenum)
            
            if array_obsdatenum.shape[0] < 12:
                continue
            # Extract bands
            bands = (img_stacking[:, i, row_id, col_id].astype(np.int64) for i in range(8))
            blues, greens, reds, nirs, swir1s, swir2s, thermals, qas = bands
            
            out_mask = select_pixel_obs(array_obsdatenum, qas, n=composite_N)
            updated_obsdates = array_obsdatenum[out_mask]
            updated_bludes = blues[out_mask]
            updated_greens = greens[out_mask]
            updated_reds = reds[out_mask]
            updated_nirs = nirs[out_mask]
            updated_swir1s = swir1s[out_mask]
            updated_swir2s = swir2s[out_mask]
            updated_thermals = thermals[out_mask]
            updated_qas = qas[out_mask]

            try:
                cold_result_singlepixel = cold_detect(updated_obsdates, updated_bludes, updated_greens, updated_reds, updated_nirs, 
                                                    updated_swir1s, updated_swir2s,
                                                    updated_thermals, updated_qas, conse=conse, t_cg=threshold, pos=pos, b_c2=True)
                cold_result.append(cold_result_singlepixel)
            except Exception as e:
                continue
                
    return cold_result


# @profile
def cold_running_nocomposite(df_cold, blockname, img_wrsid, conse, prob):
    """
        running the COLD for each block

        Args:
            df_cold: the dataframe including the path id, the observation number array, the stacking image
            blockname: the blockname for running
            img_wrsid: the WRS file including the singlepath id
            output_foldername: COLD output foldername, which determines the COLD parameter setting
        Returns:
            COLD output rec_cg
    """
    threshold = chi2.ppf(prob, 5)
    
    row_id_block = int(blockname[3:7]) # h00v03 row1750col1000
    col_id_block = int(blockname[10:14])
    
    cold_result = []
    for row_id in range(0, Block_Size):
        for col_id in range(0, Block_Size):            
            pos = row_id * Block_Size + col_id + 1
            # if pos == 1:                
            row_id_intile = row_id_block + row_id
            col_id_intile = col_id_block + col_id
            singlepathid = '%03d' % (img_wrsid[row_id_intile, col_id_intile])

            if singlepathid not in df_cold.index:
                # print(row_id, col_id, 'No corresponding Landsat observations')
                continue
            
            img_stacking = df_cold.at[singlepathid, 'stacking_data']
            obsdatenum = df_cold.at[singlepathid, 'obsnum']
            # img_stacking = df_cold['stacking_data'][(df_cold['pathid'] == singlepathid).values].values[0]
            # array_obsdatenum = df_cold['obsnum'][(df_cold['pathid'] == singlepathid).values].values[0]

            array_obsdatenum = np.array(obsdatenum)
            
            if array_obsdatenum.shape[0] < 12:
                # print('Less than 12 observations')
                # cold_result.append([0])
                continue
            # Extract bands
            bands = (img_stacking[:, i, row_id, col_id].astype(np.int64) for i in range(8))
            blues, greens, reds, nirs, swir1s, swir2s, thermals, qas = bands
            
            try:
                cold_result_singlepixel = cold_detect(array_obsdatenum, blues, greens, reds, nirs, swir1s, swir2s,
                                                    thermals, qas, conse=conse, t_cg=threshold, pos=pos, b_c2=True)
                cold_result.append(cold_result_singlepixel)
            except Exception as e:
                continue
                
    return cold_result


def cold_output(cold_result, output_rootfolder, tilename, blockname):
    """
        output the COLD rec_cg file

        Args:
            cold_result: COLD rec_cg file
            output_foldername: COLD output foldername
            tilename: the tile name
            blockname: the block name for running
        Returns:
            0
    """

    if len(cold_result) == 0:
        print('NO COLD fitted results in {} {}'.format(tilename, blockname))
    else:
        outputfile = join(output_rootfolder, tilename)
        if not os.path.exists(outputfile):
            os.makedirs(outputfile, exist_ok=True)

        outputfilename = join(outputfile, blockname + '_reccg.npy')
        np.save(outputfilename, np.hstack(cold_result))
        # print('shape of output cold results', np.shape(np.hstack(cold_result)))
        del cold_result
        gc.collect()
        
    return 0

# More efficient version
def get_all_block(region, rootpath_scratch):    
    """
    Get all the stored blocks.

    Args:
        region (str): The region name.
        rootpath_scratch (str): The root path to the scratch directory.

    Returns:
        pd.DataFrame: The dataframe containing the tile name and block name for all blocks.
    """
    rootpath_scratch = Path(rootpath_scratch)
    base_path = rootpath_scratch / 'data' / 'ARD_block' / region
    tilenamesLst = [tn for tn in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, tn))]
    tilenamesLst.sort()

    block_info = []
    for tilename in tilenamesLst:
        tilename_path = base_path / tilename
        for blockname in os.listdir(tilename_path):
            if not os.path.isdir(os.path.join(tilename_path, blockname)):
                continue
            block_info.append({
                'tilename': tilename,
                'blockname': blockname,
            })

    df_total_block = pd.DataFrame(block_info).drop_duplicates(subset=['tilename', 'blockname'])
    
    # Add 'rank' column
    df_total_block['rank'] = range(len(df_total_block))
    
    # Reset index to start from 0
    df_total_block.reset_index(drop=True, inplace=True)
    print('Number of total blocks is', len(df_total_block))
    return df_total_block


# Efficient version
def get_finished_block(output_rootfolder):
    """
    Get all the finished blocks.

    Args:
        output_rootfolder (str): The root folder where the output blocks are stored.

    Returns:
        pd.DataFrame: The dataframe containing the tile name and block name for all finished blocks.
    """
    # Get the list of block paths
    block_paths = glob.glob(join(output_rootfolder, '*', '*.npy'))
    
    # Collect block information
    block_info = []
    for rank_id, filename in enumerate(block_paths):
        block_id = os.path.basename(filename)[:-4][:14]
        tilename = filename.split('/')[-2]
        block_info.append({
            'rank': rank_id,
            'tilename': tilename,
            'blockname': block_id,
        })
    
    # Create DataFrame from collected block information
    df_finished_block = pd.DataFrame(block_info)
    
    print('Number of finished blocks is {}'.format(len(df_finished_block)))
    return df_finished_block    


def get_task_block(df_total_block, df_finished_block):
    """
    Get the block info for running, i.e., exclude the finished blocks from all blocks.

    Args:
        df_total_block (pd.DataFrame): Dataframe containing the information of all blocks.
        df_finished_block (pd.DataFrame): Dataframe containing the information of finished blocks.

    Returns:
        pd.DataFrame: The dataframe containing the tile name and block name for task blocks (waiting for running).
    """
    if df_finished_block.empty:
        # If df_finished_block is empty, return df_total_block with rank column
        df_running_block = df_total_block.copy()
        df_running_block['rank'] = range(len(df_running_block))
        df_running_block = df_running_block[['rank', 'tilename', 'blockname']]
        df_running_block.reset_index(drop=True, inplace=True)
    else:
        # Merge the two dataframes on 'tilename' and 'blockname' to find finished blocks
        merged_df = df_total_block.merge(df_finished_block, on=['tilename', 'blockname'], how='left', indicator=True)
        
        # Filter out the finished blocks
        df_running_block = merged_df[merged_df['_merge'] == 'left_only'].copy()
        
        # Add the rank column
        df_running_block['rank'] = range(len(df_running_block))
        
        # Select only the required columns
        df_running_block = df_running_block[['rank', 'tilename', 'blockname']]
        
        # Reset the index
        df_running_block.reset_index(drop=True, inplace=True)
        
    print('Number of task blocks is {}'.format(len(df_running_block)))
        
    return df_running_block


if __name__ == "__main__":
    main()