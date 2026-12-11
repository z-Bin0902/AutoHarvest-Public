"""Conservative local depth extension in the calibrated working image, without labels."""
import cv2
import numpy as np

def local_depth(raster, settings):
    rules = settings['completion']
    radius = rules['radius_pixels']
    order = sorted((dy*dy + dx*dx, dy, dx) for dy in range(-radius, radius+1)
                   for dx in range(-radius, radius+1) if 0 < dy*dy+dx*dx <= radius*radius)
    first, last = settings['valid_image_rows']
    depth = raster[first:last+1, :, 0].astype(np.float32)
    metres = depth * 50.
    valid = (metres > 0) & (metres < rules['upper_donor_depth_m'])
    kernel = np.zeros((2*radius+1, 2*radius+1), np.uint8)
    for _, dy, dx in order:
        kernel[dy+radius, dx+radius] = 1
    support = cv2.filter2D(valid.astype(np.float32), -1, kernel.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
    low = cv2.erode(np.where(valid, metres, np.float32(1000)), kernel,
                    borderType=cv2.BORDER_CONSTANT, borderValue=1000.)
    high = cv2.dilate(np.where(valid, metres, np.float32(0)), kernel,
                      borderType=cv2.BORDER_CONSTANT, borderValue=0.)
    eligible = (depth == 0) & (support >= rules['minimum_support']) & ((high-low) <= rules['maximum_depth_spread_m'])
    y, x = np.nonzero(eligible)
    source = np.pad(np.where(valid, depth, np.float32(0)), radius)
    picked = np.zeros(len(y), np.float32)
    for _, dy, dx in order:
        value = source[y+dy+radius, x+dx+radius]
        take = (picked == 0) & (value > 0)
        picked[take] = value[take]
    assert np.all(picked > 0)
    output = np.zeros(raster.shape[:2], np.float16)
    output[y+first, x] = picked
    return output

def check_raster(raster):
    assert raster.dtype == np.float16 and raster.shape == (320,416,3)
    assert np.isfinite(raster).all() and raster.min() >= 0 and raster.max() <= 1
    assert not raster[[0,-1]].any()
    measured = raster[:,:,0] > 0
    assert measured.any() and not raster[~measured].any()
    return measured
