# Author: Ji Won Suh

"""
This script reconstructs annual primary forest (PF) maps back in time
(`start_year`-`end_year`) from the final PF map, using the annual COLD breaks.

The final PF map (`final_step`, the output of FND_CFS_processing.py for the last AEF
iteration, e.g., GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat_AEF_resCOLD)
describes the end of the period (`end_year`).
A pixel that is Other (1) in the final map is converted back to PF before its
disturbance when
    (1) it was PF in the `start_year` map of the COLD time-series classification
        (`ts_step`, the output of COLD_classification_prediction.py, e.g.,
        GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat_TS) or in the final
        map, and
    (2) a resilient-filtered COLD break was detected between `start_year` and
        `end_year`.
The earliest break year is taken as the conversion year: the pixel is PF in every
year up to and including that year and keeps its final-map class afterwards.
Converted pixels get `pf_value` (default 3). All other pixels keep their final-map
class in every year.

`output_type` selects the maps written: '3class' (0 no data, 1 Other, 2 and 3 PF
classes), 'binary' (the two PF classes merged: 0 no data, 1 Other, 2 PF), or 'both'.

Inputs (under `rootpath`):
    AutomatedPFmapping/{composite}/{final_step}/{region}_{final_step}_minprop{N}_3class_mosaic_mmu{K}.tif
    AutomatedPFmapping/{composite}/{ts_step}/{region}/mosaic/{region}_{ts_step}_minprop{N}_3class_mmu{K}_{start_year}.tif
    results/{region}/COLD_output_{composite}_prob0.95_conse4_1982to2025/break_map/mosaic_resilient/mosaic_{region}_{year}_binary_break_map_resilient.tif
Output (one map per year):
    AutomatedPFmapping/{composite}/{final_step}/OGresult/{region}/{region}_{ts_step}_minprop{N}_3class_mosaic_mmu{K}_{year}_OG.tif
    AutomatedPFmapping/{composite}/{final_step}/OGresult/{region}/{region}_{ts_step}_minprop{N}_binary_mosaic_mmu{K}_{year}_OG.tif

### example ###
python3 back_in_time.py \
    --rootpath=$ROOT_PATH \
    --region=HIS \
    --final_step='GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat_AEF_resCOLD' \
    --ts_step='GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat_TS' \
    --composite_type='GreedyMaxMin6' \
    --mmu_kernel_size=7 \
    --min_class_fraction=0.01 \
    --start_year=2000 \
    --end_year=2024 \
    --output_type='both'
"""

import os
from os.path import join, exists
import numpy as np
import rasterio
from osgeo import gdal
import scriptconfig as scfg

NON_PF_VALUE = 1
PF_CLASSES = (2, 3)
BINARY_PF_VALUE = 2


class BackInTime(scfg.DataConfig):
    """
    Reconstruct annual PF maps back in time from the final PF map and COLD breaks
    """
    rootpath = scfg.Value(None, help='root path')
    region = scfg.Value(None, help="region: CUBA, HIS, JAM, PRI, or 'all'")
    final_step = scfg.Value('GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat_AEF_resCOLD',
                            help='step name of the final PF map (end_year)')
    ts_step = scfg.Value('GFW_resCOLD_cequal_AEF_resCOLD_cstrat_AEF_resCOLD_cstrat_TS',
                         help='step name of the COLD time-series classification (start_year map)')
    composite_type = scfg.Value('GreedyMaxMin6', help='NoComposite, GreedyMaxMin6, GreedyMaxMin12')
    mmu_kernel_size = scfg.Value(7, help='mmu_kernel_size, default is 7')
    min_class_fraction = scfg.Value(0.01, help='min_class_fraction used for the final PF map')
    start_year = scfg.Value(2000, help='first year of the annual maps')
    end_year = scfg.Value(2024, help='last year of the annual maps (year of the final PF map)')
    pf_value = scfg.Value(3, help='class value given to pixels converted back to PF')
    output_type = scfg.Value('both', help="'3class', 'binary' (PF classes merged), or 'both'")
    out_folder = scfg.Value(None, help='output folder (default: {final_step}/OGresult/{region})')
    overwrite = scfg.Value(False, help='overwrite existing annual maps')


def main(cmdline=1, **kwargs):
    config = BackInTime.cli(cmdline=cmdline, data=kwargs, strict=True)
    print(config)
    if config['rootpath'] is None or config['region'] is None:
        raise ValueError('--rootpath and --region are required')

    regions = ['CUBA', 'HIS', 'JAM', 'PRI'] if config['region'] == 'all' else [config['region']]
    for region in regions:
        back_in_time(region=region, **{k: config[k] for k in
                     ['rootpath', 'final_step', 'ts_step', 'composite_type', 'mmu_kernel_size', 'min_class_fraction',
                      'start_year', 'end_year', 'pf_value', 'output_type', 'out_folder', 'overwrite']})


def back_in_time(rootpath, region, final_step, ts_step, composite_type, mmu_kernel_size, min_class_fraction,
                 start_year, end_year, pf_value, output_type, out_folder, overwrite):
    if output_type not in ('3class', 'binary', 'both'):
        raise ValueError(f"output_type must be '3class', 'binary', or 'both', not {output_type!r}")
    out_types = ['3class', 'binary'] if output_type == 'both' else [output_type]
    minprop = int(round(float(min_class_fraction) * 100))
    start_year, end_year = int(start_year), int(end_year)
    processing_folder = join(rootpath, 'AutomatedPFmapping', composite_type)

    final_map_path = join(processing_folder, final_step,
                          f'{region}_{final_step}_minprop{minprop}_3class_mosaic_mmu{mmu_kernel_size}.tif')
    start_map_path = join(processing_folder, ts_step, region, 'mosaic',
                          f'{region}_{ts_step}_minprop{minprop}_3class_mmu{mmu_kernel_size}_{start_year}.tif')
    break_map_folder = join(rootpath, 'results', region,
                            f'COLD_output_{composite_type}_prob0.95_conse4_1982to2025',
                            'break_map', 'mosaic_resilient')
    if out_folder is None:
        out_folder = join(processing_folder, final_step, 'OGresult', region)
    os.makedirs(out_folder, exist_ok=True)

    for path in (final_map_path, start_map_path):
        if not exists(path):
            raise FileNotFoundError(path)

    with rasterio.open(final_map_path) as src:
        final_map = src.read(1)
        profile = src.profile.copy()
    with rasterio.open(start_map_path) as src:
        start_map = src.read(1)
    if start_map.shape != final_map.shape:
        raise ValueError(f'{region}: start map {start_map.shape} and final map {final_map.shape} differ in shape')

    # pixels that are Other in the final map but were (or are) PF
    eligible = (final_map == NON_PF_VALUE) & (np.isin(start_map, [2, 3]) | np.isin(final_map, [2, 3]))

    # earliest resilient-filtered COLD break year (the loop runs from end_year back to start_year,
    # so the value written last is the earliest year)
    conversion_year = np.full(final_map.shape, np.nan, dtype=np.float32)
    converted = np.zeros(final_map.shape, dtype=bool)
    for year in range(end_year, start_year - 1, -1):
        break_path = join(break_map_folder, f'mosaic_{region}_{year}_binary_break_map_resilient.tif')
        with rasterio.open(break_path) as src:
            break_map = src.read(1)
        if break_map.shape != final_map.shape:
            raise ValueError(f'{region}: break map {year} {break_map.shape} and final map {final_map.shape} differ in shape')
        candidate = eligible & (break_map == 1)
        conversion_year[candidate] = year
        converted |= candidate
    print(f'{region}: {int(converted.sum()):,} pixels converted back to PF before their break')

    profile.update(dtype='uint8', count=1, compress='lzw', nodata=0)
    for year in range(start_year, end_year + 1):
        annual = final_map.copy()
        annual[converted & (year <= conversion_year) & (annual == NON_PF_VALUE)] = pf_value
        n = np.bincount(annual.ravel(), minlength=4)[:4]
        print(f'{region} {year}: PF ratio = {(n[2] + n[3]) / max(n[1:].sum(), 1) * 100:.2f}%')

        for out_type in out_types:
            out_path = join(out_folder, f'{region}_{ts_step}_minprop{minprop}_{out_type}_mosaic_mmu{mmu_kernel_size}_{year}_OG.tif')
            if exists(out_path) and not overwrite:
                print(f'  {out_path} already exists, skipping (use --overwrite=True)')
                continue
            out_map = merge_pf_classes(annual) if out_type == 'binary' else annual
            with rasterio.open(out_path, 'w', **profile) as dst:
                dst.write(out_map.astype(np.uint8), 1)
            add_pyramids_color(out_path, binary=(out_type == 'binary'))


def merge_pf_classes(img_lc, pf_classes=PF_CLASSES, pf_value=BINARY_PF_VALUE):
    """
    merge the PF classes (e.g., 2 and 3) into one PF class.
    Output: 0 no data, 1 Other, `pf_value` (default 2) PF. Other values are kept.
    """
    img_binary = img_lc.copy()
    img_binary[np.isin(img_lc, pf_classes)] = pf_value
    return img_binary


def add_pyramids_color(filename_tif, binary=False, list_overview=(2, 4, 8, 16, 32, 64)):
    """
    add pyramids and color table (same colors as the other PF maps)
    """
    colors = [(255, 255, 255, 255),   # Ocean / no data
              (179, 175, 164, 255),   # Other
              (29, 101, 51, 255)]     # PF class 2 (binary: PF)
    if not binary:
        colors.append((104, 171, 95, 255))  # PF class 3
    dataset = gdal.Open(filename_tif, gdal.GA_Update)
    dataset.BuildOverviews(overviewlist=list(list_overview))
    color_table = gdal.ColorTable()
    for i, color in enumerate(colors):
        color_table.SetColorEntry(i, color)
    dataset.GetRasterBand(1).SetRasterColorTable(color_table)
    dataset = None


if __name__ == '__main__':
    main()
