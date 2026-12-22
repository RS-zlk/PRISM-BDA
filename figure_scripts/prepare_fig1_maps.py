"""Rebuild Fig. 1's offline GIS layers from BRIGHT target.zip and XYZ services."""

import csv
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[2]
GIS = ROOT / 'paper/assets/gis_ne'
SPLITS = ROOT / 'docs/background/raw_results/splits/bright_turkey_spatial_splits.csv'
ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{row}/{col}'
GRAY = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{zoom}/{row}/{col}'


def read_grids(archive):
    metadata = json.loads((ROOT / 'paper/assets/stage_b/gis_and_antakya_meta.json').read_text())
    checks = {item['sample_id']: item for item in metadata['Antakya']['tiles']}
    checks.update({key: item for key, item in metadata['cases'].items() if key.startswith('bright_turkey')})
    grids = {}
    with SPLITS.open() as stream:
        for tile in csv.DictReader(stream):
            path = f"target/{tile['source_sample_id']}_building_damage.tif"
            with Image.open(io.BytesIO(archive.read(path))) as image:
                assert image.size == (1024, 1024)
                keys = np.array(image.tag_v2[34735][4:]).reshape(-1, 4)
                assert [3072, 0, 1, 32637] in keys.tolist() and [1025, 0, 1, 1] in keys.tolist()
                tie = image.tag_v2[33922]
                assert tie[:2] == (0, 0)
                east, north = tie[3:5]
                dx, dy = image.tag_v2[33550][:2]
            sample = tile['sample_id']
            if sample in checks:
                check = checks.pop(sample)
                assert check['crs'] == 'EPSG:32637'
                np.testing.assert_allclose([dx, 0, east, 0, -dy, north], check['affine'], atol=1e-5, rtol=0)
            col, row = int(tile['mosaic_col']), int(tile['mosaic_row'])
            origin = [east - col * dx, north + row * dy]
            region = tile['region_id']
            grid = grids.setdefault(region, dict(origin=origin, pixel_m=[dx, dy], tiles=0, shape=[0, 0]))
            np.testing.assert_allclose(grid['origin'], origin, atol=1e-5, rtol=0)
            assert grid['pixel_m'] == [dx, dy]
            grid['tiles'] += 1
            grid['shape'] = [max(grid['shape'][0], row // 1024 + 1), max(grid['shape'][1], col // 1024 + 1)]
    assert not checks and sum(grid['tiles'] for grid in grids.values()) == 946
    return grids


def render(name, service, zoom, epsg, bounds, width, height):
    west, south, east, north = bounds
    cols = west + (np.arange(width) + 0.5) * (east - west) / width
    rows = north - (np.arange(height) + 0.5) * (north - south) / height
    merc_x, merc_y = Transformer.from_crs(epsg, 3857, always_xy=True).transform(*np.meshgrid(cols, rows))
    world = 2 * np.pi * 6378137
    size = 256
    pixel_x = (merc_x / world + 0.5) * (2**zoom * size) - 0.5
    pixel_y = (0.5 - merc_y / world) * (2**zoom * size) - 0.5
    left, right = int(pixel_x.min()) // size, int(np.ceil(pixel_x.max())) // size
    top, bottom = int(pixel_y.min()) // size, int(np.ceil(pixel_y.max())) // size
    mosaic = np.empty(((bottom - top + 1) * size, (right - left + 1) * size, 3), dtype=np.uint8)

    def fetch(index):
        col, row = index
        url = service.format(zoom=zoom, col=col, row=row)
        raw = subprocess.check_output(['curl', '-fsSL', '--retry', '3', '--max-time', '25', url])
        with Image.open(io.BytesIO(raw)) as image:
            assert image.size == (size, size) and image.format == 'JPEG', url
            start_col, start_row = (col - left) * size, (row - top) * size
            mosaic[start_row:start_row + size, start_col:start_col + size] = image.convert('RGB')

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, [(col, row) for col in range(left, right + 1) for row in range(top, bottom + 1)]))
    coords = [pixel_y - top * size, pixel_x - left * size]
    rgb = np.stack([map_coordinates(channel, coords, order=1) for channel in mosaic.transpose(2, 0, 1)], axis=-1)
    output = GIS / f'fig1_{name}.png'
    Image.fromarray(rgb).save(output)
    print(name, bounds, rgb.shape, flush=True)
    return dict(bounds=bounds, epsg=epsg, zoom=zoom, service='Esri Light Gray Base' if service == GRAY else 'Esri World Imagery',
                sha256=hashlib.sha256(output.read_bytes()).hexdigest())


def prepare(archive_path):
    assert hashlib.md5(archive_path.read_bytes()).hexdigest() == 'd7f48f686e0b01772949c1b5e56e3146'
    with zipfile.ZipFile(archive_path) as archive:
        grids = read_grids(archive)
    maps = {}
    for region, grid in sorted(grids.items()):
        if region > 'turkey_06':
            continue
        east, north = grid['origin']
        dx, dy = grid['pixel_m']
        rows, cols = grid['shape']
        center_x, center_y = east + cols * 512 * dx, north - rows * 512 * dy
        bounds = [center_x - 5000, center_y - 3125, center_x + 5000, center_y + 3125]
        maps[region] = render(region, GRAY, 13, 32637, bounds, 640, 400)
    east, north = grids['turkey_02']['origin']
    dx, dy = np.array(grids['turkey_02']['pixel_m']) * 1024
    bounds = [east + 5 * dx, north - 9 * dy, east + 11 * dx, north - 3 * dy]
    maps['osmaniye'] = render('osmaniye', ESRI, 16, 32637, bounds, 960, 960)
    maps['overview'] = render('overview', ESRI, 4, 4326, [-15, -13, 152, 69], 1670, 820)
    record = dict(splits_sha256=hashlib.sha256(SPLITS.read_bytes()).hexdigest(), grids=grids, maps=maps)
    (GIS / 'fig1_grid.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
