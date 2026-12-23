# Author: Ji Won Suh

"""
This script builds the training data and trains the random forest (RF) model used
to classify COLD segments into Other (1), primary wet forest (2), and primary dry
forest (3) across the Caribbean islands (JAM, PRI, HIS, CUBA).

Training samples come from the stratified (`cstrat`) sample shapefile produced by
generating_samples.py for the given `input_step`, `mmu_kernel_size`, and
`min_class_fraction`. For each sample, the COLD segment covering 1 July 2024 (the
sample year) is matched by pixel position, and 66 predictors are extracted: 63 COLD
features from seven bands (overall reflectance, slope, six harmonic coefficients,
and RMSE per band) plus elevation, slope, and aspect. Samples without a matching
segment are dropped. The COLD features are read from the COLD run given by
`composite_type` (e.g., GreedyMaxMin6), the same run used for prediction.

Each SLURM rank prepares one island and saves its x/y arrays (.npy). Rank 1 waits
for all islands, merges them into one Caribbean training set, trains the RF
(500 trees, random_state=0), and saves it as
rf_classifier_{input_step}_cstrat_TS_mmu{kernel}_{composite}_3class_minprop{N}.joblib.

"""

import joblib
import numpy as np
import os, time, sys
from os.path import join, exists
from sklearn.ensemble import RandomForestClassifier
import scriptconfig as scfg
import geopandas as gpd
from osgeo import gdal_array
from datetime import datetime
import pandas as pd
    
Block_Size = 250
Tile_Size = 2500

class RFtraining(scfg.DataConfig):
    """
    The docstring will be the description in the CLI help
    """
    rank = scfg.Value(1, help='rank')
    n_cores = scfg.Value(1, help='n_cores')
    rootpath = scfg.Value(None, help='root path')
    input_step = scfg.Value('GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD', help='input step name')
    composite_type = scfg.Value('NoComposite', help='NoComposite or GreedyMaxMin6')
    mmu_kernel_size = scfg.Value(7, help='mmu_kernel_size, default is 7')
    min_class_fraction = scfg.Value(None, help='min_class_fraction for PF class')
    

def main(cmdline=1, **kwargs):
    config = RFtraining.cli(cmdline=cmdline, data=kwargs, strict=True)
    print(config)
    rank = config['rank']
    n_cores = config['n_cores']
    rootpath =  config['rootpath']
    input_step = config['input_step']
    composite_type = config['composite_type']
    mmu_kernel_size = config['mmu_kernel_size']
    min_class_fraction = config['min_class_fraction']
    list_region = ['JAM', 'PRI', 'HIS', 'CUBA']
    
    if composite_type == 'NoComposite':
        composite_flag = 'NC' # to reduce the length of filename
    elif composite_type == 'GreedyMaxMin6':
        composite_flag = 'GMM6' # to reduce the length of filename
    else:
        composite_flag = 'GMM12' # to reduce the length of filename
        
    if min_class_fraction is None:
        min_fraction_flag = 0
    else:
        min_fraction_flag = int(min_class_fraction*100)
        
    out_step = f'{input_step}_cstrat_TS'
    out_folder = join(rootpath, 'AutomatedPFmapping', composite_type, out_step, 'training_data')
    os.makedirs(out_folder, exist_ok=True)

    # we are going to use 2nd iteration samples
    shp_path = join(rootpath, 'AutomatedPFmapping', composite_type, input_step, 'samples', f'{input_step}_cstrat_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{min_fraction_flag}.shp' )
    df = gpd.read_file(shp_path)

    each_core_task = int(np.ceil(len(list_region) / n_cores))
    for i in range(each_core_task):
        task_idx = rank - 1 + i * n_cores

        print(f"rank: {rank}")

        if task_idx > len(list_region) - 1:
            print("This is the last running task")
            continue
    
        region = list_region[task_idx]
        df_region = df[df["region"] == f"{region}"]
        df_region = attach_tile_block_info(df_region)
        
        filename_xtraining = join(out_folder, f'{region}_x_training_{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{min_fraction_flag}.npy')
        filename_ytraining = join(out_folder, f'{region}_y_training_{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{min_fraction_flag}.npy')
        
        if exists(filename_xtraining) and exists(filename_ytraining):
            if rank != 1:
                print(f"Rank {rank} is done, exiting")
                sys.exit(0)
                break
            
        else:
            x_training, y_training = get_x_y_training_with_ancillary(rootpath,
                                                            region=region,
                                                            df_selectedsamples=df_region,
                                                            composite_type=composite_type,
                                                            sample_year=2024)

            np.save(filename_xtraining, x_training)
            np.save(filename_ytraining, y_training)
            
    if rank == 1:
        out_x_path = join(out_folder, f'caribbean_x_training_{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{min_fraction_flag}.npy')
        out_y_path = join(out_folder, f'caribbean_y_training_{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{min_fraction_flag}.npy')
        
        if not exists(out_x_path) and not exists(out_y_path):
            list_x_files = [
                join(out_folder, f'{region}_x_training_{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{min_fraction_flag}.npy')
                for region in list_region
            ]

            list_y_files = [
                join(out_folder, f'{region}_y_training_{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{min_fraction_flag}.npy')
                for region in list_region
            ]

            max_wait_time = 3600  # 1 hour
            start_time = time.time()

            while True:
                exist_x = [exists(f) for f in list_x_files]
                exist_y = [exists(f) for f in list_y_files]

                n_ready = sum([x and y for x, y in zip(exist_x, exist_y)])

                print(f"Waiting for region npy files... {n_ready}/{len(list_region)} ready")

                if n_ready == len(list_region):
                    break

                if time.time() - start_time > max_wait_time:
                    raise TimeoutError("Timeout waiting for region npy files")

                time.sleep(10)

            print("All region files ready. Merging...")

            list_x = []
            list_y = []

            for fx, fy in zip(list_x_files, list_y_files):
                x = np.load(fx)
                y = np.load(fy)

                list_x.append(x)
                list_y.append(y)

            x_caribbean = np.concatenate(list_x, axis=0)
            y_caribbean = np.concatenate(list_y, axis=0)
            # print(x_caribbean.shape, y_caribbean.shape)

            np.save(out_x_path, x_caribbean)
            np.save(out_y_path, y_caribbean)

            print(f"Saved Caribbean training data: {x_caribbean.shape}, {y_caribbean.shape}")
        
        else:
            x_caribbean = np.load(out_x_path)
            y_caribbean = np.load(out_y_path)
            
        # --------------------------------
        # 3. train RF
        # --------------------------------
        rf = train_rf(x_caribbean, y_caribbean)
        joblib.dump(
            rf,
            join(out_folder, f'rf_classifier_{out_step}_mmu{mmu_kernel_size}_{composite_flag}_3class_minprop{min_fraction_flag}.joblib')
        )
        
    else:
        print(f'{rank} exit')
        return


def get_tile_block_hv(row, col):
    """
    Convert region-scale row/col into:
    - tile_name (hXXvXX)
    - block_name (rowXXXXcolXXXX)
    - row_in_block, col_in_block
    """
    v = row // Tile_Size   # vertical index
    h = col // Tile_Size   # horizontal index

    tile_name = f"h{h:02d}v{v:02d}"
    row_in_tile = row % Tile_Size
    col_in_tile = col % Tile_Size
    block_row_offset = (row_in_tile // Block_Size) * Block_Size
    block_col_offset = (col_in_tile // Block_Size) * Block_Size

    block_name = f"row{block_row_offset:04d}col{block_col_offset:04d}"
    row_in_block = row_in_tile % Block_Size
    col_in_block = col_in_tile % Block_Size

    return {
        "tile_name": tile_name,
        "block_name": block_name,
        "row_in_block": row_in_block,
        "col_in_block": col_in_block
    }


def attach_tile_block_info(df):
    results = df.apply(
        lambda x: get_tile_block_hv(x['row'], x['col']),
        axis=1,
        result_type='expand'
    )

    results.columns = ['tilename', 'blockname', 'row_id_in_block', 'col_id_in_block']

    df = pd.concat([df, results], axis=1)

    return df


def read_ancillary_data(rootpath, region, tilename, blockname):
    """
        read the DEM, slope, aspect, canopy height for the block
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

    row_id_intile = int(blockname[3:7])
    col_id_intile = int(blockname[10:14])
    img_dem_block = img_dem[row_id_intile:row_id_intile + Block_Size, col_id_intile:col_id_intile + Block_Size]
    img_slope_block = img_slope[row_id_intile:row_id_intile + Block_Size, col_id_intile:col_id_intile + Block_Size]
    img_aspect_block = img_aspect[row_id_intile:row_id_intile + Block_Size, col_id_intile:col_id_intile + Block_Size]
    
    return img_dem_block, img_slope_block, img_aspect_block


def datetime_to_datenum(dt):
    python_datenum = dt.toordinal()
    return python_datenum


def get_x_y_training_with_ancillary(rootpath, region, df_selectedsamples, composite_type, sample_year):

    """
        save the refined x_training and y_training data
        Args:
            df_selectedsamples: the dataframe containing the information of selected training samples
        Returns:
            x_training_withdem, y_training_withdem
    """
    list_blockname = df_selectedsamples['tilename'] + df_selectedsamples['blockname'].astype(str) + str(sample_year)
    list_unique = list(set(list_blockname))
    x_training_withdem = []
    y_training_withdem = []
    
    for i_unique, unique in enumerate(list_unique):
        tilename, blockname, sample_year = unique[0:6], unique[6:20], unique[20:24]
        img_dem_block, img_slope_block, img_aspect_block = read_ancillary_data(rootpath, region, tilename, blockname)

        mask_df = (df_selectedsamples['tilename'] == tilename) & (df_selectedsamples['blockname'] == blockname)
        df_eachblock = df_selectedsamples[mask_df].copy()
        y_data_each_block, list_cold_training = training_sample_preparation_cold_reccg(rootpath, region, df_eachblock, sample_year, composite_type)
        
        if len(y_data_each_block) > 0:
            try:
                array_cold_training_each_block = np.array([list_cold_training]).T[:, 0] # (734154, 734666, 734730, 51285, 14, 4, 100, [[ 5.60953369e+02,  0.00000000e+00,  0.00000000e+00,  1.24637772e+02,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00], [ 9.11512451e+02,  0.00000000e+00,  0.00000000e+00,  1.72068665e+02,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00], [ 9.44128967e+02,  0.00000000e+00,  0.00000000e+00,  2.92470886e+02,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00], [-5.16137156e+05,  7.06995166e+03, -4.13045563e+02, -1.40995377e+02,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00], [-3.42617688e+05,  4.70443018e+03,  1.26315414e+02,  3.53525208e+02,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00], [ 2.03684141e+05, -2.74930933e+03,  1.62924622e+02,  4.28369171e+02,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00], [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00]], [ 93.86992 , 125.66722 , 121.216064, 143.09404 , 205.2404  , 200.29416 ,   0.      ], [  94.544464,  169.6146  ,  372.78012 , -616.25024 ,  536.27246 ,  679.8155  ,    0.      ])
                x_data_each_block = prepare_xdata_with_ancillary(array_cold_training_each_block,
                                                                img_dem_block, img_slope_block, img_aspect_block)
                x_training_withdem.append(x_data_each_block)
                y_training_withdem.append(y_data_each_block)
            except:
                continue
    
    # Concatenate the x and y training data        
    x_training_withdem = np.concatenate(x_training_withdem, axis=0)
    y_training_withdem = np.concatenate(y_training_withdem, axis=0)
    
    return x_training_withdem, y_training_withdem


def training_sample_preparation_cold_reccg(rootpath, region, df_interpretation_sample, sample_year, composite_type):
    """
        get the training sample and list of COLD reccg (prepare for getting the training data)
        Args:
            df_interpretation_sample:
        Returns:
            y_training: the y training data
            list_cold_reccg_training: list of the COLD reccg for the matched training samples
    """
    list_blockname = df_interpretation_sample['tilename'].values + df_interpretation_sample['blockname'].values
    list_unique = list(set(list_blockname))

    list_cold_reccg_training = []  # list to store the COLD rec_cg for the training samples
    y_training = np.array([], dtype=float)

    mask_match_df = np.zeros(len(df_interpretation_sample), dtype=bool)
    for i_unique, unique in enumerate(list_unique):
        tilename, blockname = unique[0:6], unique[6:20]
        filename_cold_reccg = join(
            rootpath,
            'results',
            region,
            f'COLD_output_{composite_type}_prob0.95_conse4_1982to2025',
            tilename,
            f'{blockname}_reccg.npy')
                
        if os.path.exists(filename_cold_reccg) == False:
            print('{} not exist'.format(filename_cold_reccg))
            pass
        else:
            cold_reccg = np.load(filename_cold_reccg)  # read the COLD outputs

            mask_df = (df_interpretation_sample['tilename'] == tilename) & (df_interpretation_sample['blockname'] == blockname)
            df_interpretation_sample_each_block = df_interpretation_sample[mask_df].copy()
            list_cold_reccg_training_each_block = []   # list to store the COLD rec_cg for the training samples
            mask_training = np.ones(len(df_interpretation_sample_each_block), dtype=bool)  
            for i_row in range(0, len(df_interpretation_sample_each_block)):
                row_id_in_block = df_interpretation_sample_each_block.loc[df_interpretation_sample_each_block.index[i_row], 'row_id_in_block']
                col_id_in_block = df_interpretation_sample_each_block.loc[df_interpretation_sample_each_block.index[i_row], 'col_id_in_block']
                pos_trainingsample = row_id_in_block * Block_Size + col_id_in_block + 1  # the pos parameter in the COLD_reccg

                target_obsnum = datetime_to_datenum(datetime(year=int(sample_year), month=7, day=1))
                try:
                    cold_results_trainingsample = cold_reccg[cold_reccg['pos'] == pos_trainingsample]  # get the COLD results for the training sample
                except:
                    continue
                if len(cold_results_trainingsample) == 0:
                    # print('{}: 1 no matching COLD results at tile {} in row:{} col:{}'.format(i_row, tilename, row_id_in_block, col_id_in_block))
                    mask_training[i_row] = False
                else:
                    match_flag = 0
                    for i in range(0, len(cold_results_trainingsample)):
                        t_start = cold_results_trainingsample[i]['t_start']
                        t_end = cold_results_trainingsample[i]['t_end']

                        if (t_start <= target_obsnum) & (t_end >= target_obsnum):
                            match_flag = 1
                            # print(i_row, 'matched type 1', target_obsnum)
                            break

                        # if the training sample interpretation date is 2025 while the COLD rec_cg does not reach the data,
                        # if the COLD rec_cg ends in 2025, then the COLD rec_cg will be selected
                        elif (t_end < target_obsnum) & (t_end > datetime_to_datenum(datetime(year=2025, month=1, day=1))) \
                                & (target_obsnum == datetime_to_datenum(datetime(year=2025, month=7, day=1))):
                            match_flag = 1
                            break

                    if match_flag == 0:
                        mask_training[i_row] = False
                    else:
                        cold_block = cold_results_trainingsample[i]
                        list_cold_reccg_training_each_block.append(cold_results_trainingsample[i])
            
            y_training_each_block = df_interpretation_sample_each_block['class'][mask_training].values
            mask_match_df[mask_df] = mask_training

            # append the COLD reccg from each block
            for p in list_cold_reccg_training_each_block:
                list_cold_reccg_training.append(p)
            
            # append the y_training from each block
            y_training = np.concatenate([y_training, y_training_each_block])
            y_training = y_training.astype(float)

    return y_training, list_cold_reccg_training


def prepare_xdata_with_ancillary(cold_reccg, img_dem_block, img_slope_block, img_aspect_block):
    """
        prepare the predictor variables incorporating COLD coefficient and topography information (elevation, slope, and aspect information)
        The structure of the predictor variables includes
        (1) central overall surface reflectance of the temporal segment
        (2) slope
        (3) harmonic coefficient
        (4) RMSE
        (5) elevation, slope, aspect, and canopy height

        Args:
            cold_reccg
            img_dem_block
            img_slope_block
            img_aspect_block
            img_canopyheight_block
            img_forest_structure_block
        Returns:
            x_data
    """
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
    # print('x_data shape', x_data.shape)    
    return x_data


def train_rf(X, Y):
    start = time.perf_counter()

    rf = RandomForestClassifier(
        n_estimators=500,
        random_state=0,
        n_jobs=-1
    )

    rf.fit(X, Y)

    print("RF training time:", time.perf_counter() - start)
    return rf


if __name__ == "__main__":
    main()