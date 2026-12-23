"""
Author: Ji Won Suh
An example showing the process of creating ARD dataset from the Landsat Collection 2 Level 2

Major steps:
1. Unzipping the .tar file to folder '{rootpath}/data/Level2_stacking'
2. Stacking bands and decoding QA band
3. Cliping the stacked image to each ARD block, do not save the file
4. Clip each ARD file into each block, the block size is 250 by 250 pixels
"""

import os, time, logging
from os.path import join
import shutil
import numpy as np
from osgeo import gdal_array, gdal, gdalconst
import tarfile, gc
import fiona
from shapely.geometry import Polygon
import scriptconfig as scfg

# Global variables
RES = 30
NRow, NCol = 2500, 2500 # ARD-like tile size (2500 x 2500)
Block_Size = 250 # subset of block size (250 x 250) --> total 100 blocks in one tile


class PreARDProcessing(scfg.DataConfig):
    """
    The docstring will be the description in the CLI help
    """
    rank = scfg.Value(None, help='number of rank')
    n_cores = scfg.Value(None, help='number of cores')
    root_path = scfg.Value(None, type=str, help='root path')
    tar_fpath = scfg.Value(None, help='.tar file path')
    path_and_row = scfg.Value(None, type=str, help='six digit for path and row, e.g., 010046')
    region = scfg.Value(None, help='Study region: HIS, PRI, CUBA, JAM')

    """
    Command line example
    python3 CustomizedARD_processing.py \
        --rank=1 \
        --n_cores=1 \
        --root_path=$ROOT_PATH \
        --path_and_row='010046' \
        --region='HIS'
    """
def main(cmdline=1, **kwargs):
    config = PreARDProcessing.cli(cmdline=cmdline, data=kwargs, strict=True)
    print(config)
    rank = config['rank']
    n_cores = config['n_cores']
    rootpath = config['root_path']
    tar_fpath = config['tar_fpath'] # In case, you want to target specific tar file only.
    path_and_row = config['path_and_row']
    region = config['region']
    data_path = join(rootpath, 'data', 'Level2')
    
    # Collect .tar files that need to be processed
    final_zip_list = []
    if path_and_row is not None:
        landsat_folders = ['landsat_tm_c2_l2', 'landsat_etm_c2_l2', 'landsat_ot_c2_l2']
        for root, dirs, files in os.walk(data_path):
            for dir in dirs:
                if any(folder in dir for folder in landsat_folders):
                    zip_path = os.path.join(data_path, str(dir), str(path_and_row))
                    if not os.path.exists(zip_path):
                        continue
                    zip_file_list = os.listdir(zip_path)
                    for item in zip_file_list:
                        # Temporary treat error
                        if not any(exclude_str in item for exclude_str in ['014044_19940410', '014044_19861114', '014044_1986092', '014044_19870117', '013045_20120311']):
                            if any(sensor in item for sensor in ['LT04', 'LT05', 'LE07', 'LC08', 'LC09']):                            
                                final_zip_list.append(join(zip_path, item))                            
    
    if tar_fpath is not None:
        final_zip_list.append(tar_fpath)
    
    if len(final_zip_list) == 0:        
        final_zip_list = [file[:-4] for file in os.listdir(join(rootpath, 'data', 'Level2_stacking', path_and_row))]

    # HPC setting for parallel processing
    final_zip_list.sort(reverse=True)
    ranks_percore = int(np.ceil(len(final_zip_list))/ n_cores)    

    for idx in range(ranks_percore):
        i = n_cores * idx + rank - 1
        preprocess(region, rootpath, final_zip_list[i])
    
    # Delete original .tar file after preprocessing to clear up for storage
    for idx in range(ranks_percore):
        i = n_cores * idx + rank - 1
        zip_fname = final_zip_list[i]
        image_basename = zip_fname.split('/')[-1][:-4]
        # print(image_basename)
        raw_etm_zip = join(rootpath, 'data', 'Level2', 'landsat_etm_c2_l2', path_and_row, f'{image_basename}.tar')
        raw_tm_zip = join(rootpath, 'data', 'Level2', 'landsat_tm_c2_l2', path_and_row, f'{image_basename}.tar')
        raw_ot_zip = join(rootpath, 'data', 'Level2', 'landsat_ot_c2_l2', path_and_row, f'{image_basename}.tar')
        
        if os.path.exists(raw_etm_zip):
            os.remove(raw_etm_zip)
        elif os.path.exists(raw_tm_zip):
            os.remove(raw_tm_zip)
        elif os.path.exists(raw_ot_zip):
            os.remove(raw_ot_zip)


def preprocess(region, rootpath, zip_fname):
    image_basename = os.path.basename(zip_fname)
    image_basename = os.path.splitext(image_basename)[0]

    path_and_row = image_basename.split('_')[2]
    print(f'Strting stacking process...: {zip_fname}')
    logging.info(f'Strting stacking process...: {zip_fname}')

    if '_stack' in image_basename:
        filename_output = join(rootpath, 'data', 'Level2_stacking', path_and_row, f'{image_basename}.tif')
        print("filename_output", filename_output)
        image_basename = image_basename[:-6]
    else:
        filename_output = join(rootpath, 'data', 'Level2_stacking', path_and_row, f'{image_basename}_stack.tif')
    if os.path.exists(filename_output):
        # if the stacking.tif already exists, no need to do the stacking again, just create the ARD block
        print('the stacking already finished for {}'.format(image_basename))
        # logging.info('the stacking already finished for {}'.format(image_basename))
        filename_stacking_output = join(rootpath, 'data', 'Level2_stacking', path_and_row, image_basename + '_stack.tif')
    else:
        start_time_stacking = time.perf_counter()
        path_temp_zip, filename_stacking_output= stacking_zip_file(rootpath=rootpath, filename_zip=zip_fname,
                                                                    path_and_row=path_and_row,
                                                                    image_basename=image_basename)
        end_time_stacking = time.perf_counter()
        logging.info('stacking running time:{}'.format(end_time_stacking-start_time_stacking))

        # delete the unzip folder
        shutil.rmtree(path_temp_zip, ignore_errors=True)
        logging.info('the stacking finished for {}'.format(image_basename))
        
    gc.collect()

    # create the ARD_block
    start_time_blocking = time.perf_counter()
    logging.info('Creating ARD block...')
    create_ARD_block(rootpath, region, filename_stacking_output, path_and_row=path_and_row,image_basename=image_basename,
                    path_output=rootpath)
    end_time_blocking = time.perf_counter()
    logging.info('blocking running time:{}'.format(end_time_blocking - start_time_blocking))
    
    logging.info('Creating ARD block...')
    write_finish_flag(rootpath, path_and_row, image_basename)
    print(f'the blocking finished for {image_basename}')
    logging.info('the blocking finished for {}'.format(image_basename))

    
def qabitval_array(packedint_array):
    """
    Institute a hierarchy of qa values that may be flagged in the bitpacked
    value.
    fill > cloud > shadow > snow > water > clear
    Args:
        packedint: int value to bit check
    Returns:
        offset value to use
    """

    # the flag mentioned in Landsat Collection 2, reference: collection 2 level 2 guide book
    QA_DILATED_CLOUD = 1
    # QA_CIRRUS = 2
    QA_CLOUD = 3
    QA_SHADOW = 4
    QA_SNOW = 5
    QA_CLEAR = 6
    QA_WATER = 7
    QA_FILL = 255

    unpacked = np.full(packedint_array.shape, QA_FILL)

    QA_DILATED_CLOUD_unpacked = np.bitwise_and(packedint_array, 1 << QA_DILATED_CLOUD)
    # QA_CIRRUS_unpacked = np.bitwise_and(packedint_array, 1 << QA_CIRRUS)
    QA_CLOUD_unpacked = np.bitwise_and(packedint_array, 1 << QA_CLOUD)
    QA_SHADOW_unpacked = np.bitwise_and(packedint_array, 1 << QA_SHADOW)
    QA_SNOW_unpacked = np.bitwise_and(packedint_array, 1 << QA_SNOW)
    QA_CLEAR_unpacked = np.bitwise_and(packedint_array, 1 << QA_CLEAR)
    QA_WATER_unpacked = np.bitwise_and(packedint_array, 1 << QA_WATER)

    QA_CLOUD_output = 4
    QA_SHADOW_output = 2
    QA_SNOW_output = 3
    QA_CLEAR_output = 0
    QA_WATER_output = 1
    QA_FILL_output = 255

    unpacked[QA_DILATED_CLOUD_unpacked > 0] = QA_CLOUD_output
    # unpacked[QA_CIRRUS_unpacked > 0] = QA_CLOUD_output
    unpacked[QA_CLOUD_unpacked > 0] = QA_CLOUD_output

    unpacked[QA_SHADOW_unpacked > 0] = QA_SHADOW_output
    unpacked[QA_SNOW_unpacked > 0] = QA_SNOW_output
    unpacked[QA_CLEAR_unpacked > 0] = QA_CLEAR_output
    unpacked[QA_WATER_unpacked > 0] = QA_WATER_output

    return unpacked


def stacking_zip_file(rootpath, filename_zip, path_and_row, image_basename):
    """
        (1) unzipping the downloaded Landsat zip file
        (2) stacking the Landsat image

        Args
        filename_zip
        path_and_row
        image_basename
    """

    # temporary output directory of the zip file, this folder will be deleted after stacking
    output_directory_unzip = join(rootpath, 'data', 'unzip_temp', image_basename)

    os.makedirs(output_directory_unzip, exist_ok=True)

    B1 = join(output_directory_unzip, image_basename + '_SR_B1.TIF')
    B2 = join(output_directory_unzip, image_basename + '_SR_B2.TIF')
    B3 = join(output_directory_unzip, image_basename + '_SR_B3.TIF')
    B4 = join(output_directory_unzip, image_basename + '_SR_B4.TIF')
    B5 = join(output_directory_unzip, image_basename + '_SR_B5.TIF')
    B6 = join(output_directory_unzip, image_basename + '_SR_B6.TIF')
    B7 = join(output_directory_unzip, image_basename + '_SR_B7.TIF')
    B10 = join(output_directory_unzip, image_basename + '_ST_B10.TIF')
    if os.path.exists(B1) and os.path.exists(B2) and os.path.exists(B3) and os.path.exists(B4) and os.path.exists(B5) and os.path.exists(B6) and os.path.exists(B7):
        unzip = True
    elif os.path.exists(B2) and os.path.exists(B3) and os.path.exists(B4) and os.path.exists(B5) and os.path.exists(B6) and os.path.exists(B7) and os.path.exists(B10):
        unzip = True
    else:
        unzip = False
    if not unzip:
        with tarfile.open(filename_zip) as tar_ref:
            tar_ref.extractall(output_directory_unzip)

    # band settings for Landsat 4, 5,7 and Landsat 8 are different
    if (image_basename[0:4] == 'LE07') | (image_basename[0:4] == 'LT05') | ((image_basename[0:4] == 'LT04')):

        # optical bands
        img_B1 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B1.TIF'))
        img_B2 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B2.TIF'))
        img_B3 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B3.TIF'))
        img_B4 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B4.TIF'))
        img_B5 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B5.TIF'))
        img_B7 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B7.TIF'))

        # thermal bands
        img_B6 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_ST_B6.TIF'))

        # image quality control
        # 0 -- clear; 1 -- water; 2 -- shadow; 3 -- snow; 4 -- cloud; 255 -- fill value
        img_QC = qabitval_array(gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_QA_PIXEL.TIF')))

    else:
        # optical bands
        img_B1 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B2.TIF'))
        img_B2 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B3.TIF'))
        img_B3 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B4.TIF'))
        img_B4 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B5.TIF'))
        img_B5 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B6.TIF'))
        img_B7 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_SR_B7.TIF'))

        # thermal bands
        img_B6 = gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_ST_B10.TIF'))

        # image quality control
        # 0 -- clear; 1 -- water; 2 -- shadow; 3 -- snow; 4 -- cloud; 255 -- fill value
        img_QC = qabitval_array(gdal_array.LoadFile(join(output_directory_unzip, image_basename + '_QA_PIXEL.TIF')))

    ##
    # scale the optical surface reflectance to 0-10000
    img_B1 = 10000 * (img_B1 * 2.75e-05 - 0.2)
    img_B2 = 10000 * (img_B2 * 2.75e-05 - 0.2)
    img_B3 = 10000 * (img_B3 * 2.75e-05 - 0.2)
    img_B4 = 10000 * (img_B4 * 2.75e-05 - 0.2)
    img_B5 = 10000 * (img_B5 * 2.75e-05 - 0.2)
    img_B7 = 10000 * (img_B7 * 2.75e-05 - 0.2)

    # thermal band
    img_B6 = 10 * (img_B6 * 0.00341802 + 149)

    # preparation for output the stacking file
    obj_proj = gdal.Open(join(output_directory_unzip, image_basename + '_SR_B1.TIF'))
    src_proj = obj_proj.GetProjection()
    src_geotrans = obj_proj.GetGeoTransform()

    bands, nrows, ncols = 8, np.shape(img_B1)[0], np.shape(img_B1)[1]
    img_stack_output = np.zeros((bands, nrows, ncols), dtype=np.int16)
    img_stack_output[0, :, :] = img_B1

    # band sequence: blue, green, red, nir, swir1, swir2, thermal, QC
    img_stack_output[0, :, :] = img_B1
    img_stack_output[1, :, :] = img_B2
    img_stack_output[2, :, :] = img_B3
    img_stack_output[3, :, :] = img_B4
    img_stack_output[4, :, :] = img_B5
    img_stack_output[5, :, :] = img_B7
    img_stack_output[6, :, :] = img_B6
    img_stack_output[7, :, :] = img_QC

    # output the stacking file
    path_output = join(rootpath, 'data', 'Level2_stacking', path_and_row)
    if not os.path.exists(path_output):
        os.makedirs(path_output)
    filename_output = join(path_output, image_basename + '_stack.tif')

    print('output filename of the stacking file: {}'.format(filename_output))

    obj_save = gdal.GetDriverByName('GTiff').Create(filename_output, ncols, nrows, bands, gdalconst.GDT_Int16)
    obj_save.SetGeoTransform(src_geotrans)
    obj_save.SetProjection(src_proj)
    for i_bands in range(0, bands):
        band = obj_save.GetRasterBand(i_bands + 1)
        band.WriteArray(img_stack_output[i_bands, :, :])

    del obj_save
    del img_B1, img_B2, img_B3, img_B4, img_B5, img_B6, img_B7, img_QC, img_stack_output
    
    gc.collect()
    
    return output_directory_unzip, filename_output


def create_ARD_block(rootpath, region, filename_stacking_output, path_and_row, image_basename, path_output):
    """
        create the block based on the stacking file, major steps include:
        (1) project the original file to the ARD projection system
        (2) clip the projected file to each tile
        (3) split the results into each block

        Args:
            filename_stacking_output:
            path_and_row:
            image_basename:
            path_output: the path to output the blocking file, such as join(rootpath, 'data', 'blocking_flag', path_and_row)
    """

    dst_proj = 'PROJCS["Albers_Conic_Equal_Area",GEOGCS["WGS 84",DATUM["WGS_1984",'     \
               'SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'     \
               'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Albers_Conic_Equal_Area"],'     \
               'PARAMETER["latitude_of_center",23],PARAMETER["longitude_of_center",-96],PARAMETER["standard_parallel_1",29.5],'     \
               'PARAMETER["standard_parallel_2",45.5],PARAMETER["false_easting",0],PARAMETER["false_northing",0],'     \
               'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH]]'
               
    obj_stack = gdal.Open(filename_stacking_output)
    # project the original file into the VRT format, determine the boundary of the Landsat image
    params_VRT = gdal.WarpOptions(format='VRT', dstSRS=dst_proj, xRes=RES, yRes=RES,
                                  resampleAlg=gdal.GRIORA_NearestNeighbour, dstNodata=255)
    dst_boundary = gdal.Warp(destNameOrDestDS='', srcDSOrSrcDSTab=obj_stack, options=params_VRT)

    dstboundary_geotrans = dst_boundary.GetGeoTransform()
    x_size, y_size = dst_boundary.RasterXSize, dst_boundary.RasterYSize

    xLeft = dstboundary_geotrans[0]
    yTop = dstboundary_geotrans[3]
    xRight = xLeft + x_size * RES
    yBottom = yTop - y_size * RES
    p_img = Polygon([(xLeft, yBottom), (xLeft, yTop), (xRight, yTop), (xRight, yBottom)])
    
    path_shp = join(rootpath, 'data', 'tile_grid', region, 'individual_grid')
    if region == 'CUBA':
        tilelist = ['h00v02','h00v03',
                    'h01v01','h01v02','h01v03',
                    'h02v01','h02v02','h02v03',
                    'h03v00','h03v01','h03v02','h03v03',
                    'h04v00','h04v01','h04v02','h04v03',
                    'h05v00','h05v01','h05v02',
                    'h06v00','h06v01','h06v02',
                    'h07v00','h07v01','h07v02',
                    'h08v00','h08v01','h08v02','h08v03',
                    'h09v00','h09v01','h09v02','h09v03',
                    'h10v00','h10v01','h10v02','h10v03','h10v04',
                    'h11v01','h11v02','h11v03','h11v04',
                    'h12v01','h12v02','h12v03','h12v04',
                    'h13v02','h13v03',
                    'h14v02','h14v03',
                    'h15v02','h15v03',
                    ]
    elif region == 'JAM':
        tilelist = ['h00v00','h00v01', 'h01v00','h01v01', 'h02v00','h02v01', 'h03v00','h03v01']
    elif region == 'PRI':
        tilelist = ['h00v01', 'h01v00', 'h01v01', 'h02v00', 'h02v01', 'h03v00']
    elif region == 'HIS' :
        tilelist = ['h00v03',
                        'h01v00','h01v01','h01v02','h01v03',
                        'h02v00','h02v01','h02v02','h02v03',
                        'h03v00','h03v01','h03v02','h03v03',
                        'h04v00','h04v01','h04v02','h04v03',
                        'h05v00','h05v01','h05v02',
                        'h06v00','h06v01','h06v02',
                        'h07v00','h07v01',
                        'h08v00','h08v01',
                        ]
    # list_filename_shp = glob.glob(join(path_shp, '*.shp'))   # be careful with the file order
    ignore = []
    # TODO: by region it has different range
    # CUBA: range(80), h_index = i_shp // 5, v_index = i_shp % 5
    for i_shp in range(80):
        h_index = i_shp // 5
        v_index = i_shp % 5
        tilename = 'h' + '%02d' % h_index + 'v' + '%02d' % v_index
        if tilename in tilelist:               
            filename_shp = join(path_shp, '{}.shp'.format(tilename))
            if os.path.exists(filename_shp):
                # read the shapefile, get the location information
                shp = fiona.open(filename_shp)
                bds = shp.bounds

                ll = (bds[0], bds[1])
                ur = (bds[2], bds[3])
                coords = list(ll + ur)
                xmin_shp, xmax_shp, ymin_shp, ymax_shp = coords[0], coords[2], coords[1], coords[3]

                p_shp = Polygon([(xmin_shp, ymin_shp), (xmin_shp, ymax_shp), (xmax_shp, ymax_shp), (xmax_shp, ymin_shp)])
                
                if p_img.intersects(p_shp) == True:
                    try:
                        params = gdal.WarpOptions(format='VRT', dstSRS=dst_proj,
                                                outputBounds=[xmin_shp, ymin_shp, xmax_shp, ymax_shp], xRes=RES, yRes=RES,
                                                resampleAlg=gdal.GRIORA_NearestNeighbour, dstNodata=255)
                        dst = gdal.Warp(destNameOrDestDS='', srcDSOrSrcDSTab=obj_stack, options=params)
                        img_ard = dst.ReadAsArray()
                        del dst

                        if (np.unique(img_ard[-1, :, :]) == 255).all() == True:
                            # print('the whole tile is invalid: {}_{}'.format(path_and_row, tilename))
                            pass
                        else:
                            logging.info('clip the ARD tile: {}_{}'.format(path_and_row, tilename))
                            # clip the ARD .tif image into different blocks
                            for row_id in range(0, NRow, Block_Size):
                                for col_id in range(0, NCol, Block_Size):

                                    block_id = 'row' + '%04d' % row_id + 'col' + '%04d' % col_id

                                    img_ard_block = img_ard[:, row_id:row_id + Block_Size, col_id:col_id + Block_Size]

                                    if (np.unique(img_ard_block[-1, :, :]) == 255).all() == True:
                                        pass
                                    else:
                                        output_folder_ARD_block = join(path_output, 'data', 'ARD_block', region, tilename, block_id)
                                        if not os.path.exists(output_folder_ARD_block):
                                            os.makedirs(output_folder_ARD_block)

                                        output_filename_ARD_block = join(output_folder_ARD_block, '{}_{}_{}.npy'.format(image_basename, tilename, block_id))
                                        if os.path.exists(output_filename_ARD_block):
                                            pass
                                        np.save(output_filename_ARD_block, img_ard_block)

                    except Exception as e:
                        logging.info('{} clip failed'.format(tilename))
                        print(e)
                        pass

    return None


def write_finish_flag(rootpath, path_and_row, image_basename):
    """
        write the stacking finished block .txt file

        Args:
            path_and_row
            image_basename
    """

    output_folder_blocking_flag = join(rootpath, 'data', 'blocking_flag', path_and_row)
    if not os.path.exists(output_folder_blocking_flag):
        os.makedirs(output_folder_blocking_flag, exist_ok=True)
    filaname_blockflag = join(output_folder_blocking_flag, '{}.txt'.format(image_basename))
    f = open(filaname_blockflag, 'w')
    f.write('{} blocking finished'.format(image_basename))
    f.close()

    return None


if __name__ == "__main__":
    main()