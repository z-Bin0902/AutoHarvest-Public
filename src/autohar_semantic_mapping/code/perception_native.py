"""Bounded, frame-local acceleration for the live perception path."""
from array import array
import ctypes
import numpy as np
from bindings import NATIVE


def _array(value, dtype):
    return np.require(value, dtype=dtype, requirements=('C', 'A'))


class PerceptionKernels:
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path))
        ptr = ctypes.c_void_p
        size = ctypes.c_size_t
        double = ctypes.c_double
        integer = ctypes.c_int
        self.lib.scan_indices.argtypes = [ptr, ptr, size, double, double, ptr, ptr, size, ptr,
                                          ctypes.POINTER(ctypes.c_int64)]
        self.lib.scan_indices.restype = ctypes.c_int64
        self.lib.visible_pixels.argtypes = [ptr, size, ptr, integer, integer, integer, double,
                                            ptr, ptr, ptr]
        self.lib.visible_pixels.restype = ctypes.c_int64
        self.lib.normalize_rgb_chw.argtypes = [ptr, size, ptr, ptr]
        self.lib.normalize_rgb_chw.restype = None

    def scan_indices(self, points, times, limits, upright, boxes):
        points = _array(points, np.float32)
        times = _array(times, np.float64)
        n = len(points)
        if points.shape != (n, 4) or times.shape != (n,):
            raise ValueError('Invalid scan arrays')
        if upright is not None:
            upright = _array(upright, np.float64)
            if upright.shape != (n, 3):
                raise ValueError('Invalid upright scan coordinates')
        bounds = _array([[b['min_m'], b['max_m']] for b in boxes], np.float64)
        if len(boxes) and (bounds.shape != (len(boxes), 2, 3) or upright is None):
            raise ValueError('Invalid self-filter boxes')
        # Match NumPy scalar promotion when comparing the reference float32 norm.
        lower, upper = (float(np.asarray(x, dtype=np.result_type(points.dtype, x))) for x in limits)
        indices = np.empty(n, dtype=np.int64)
        removed = ctypes.c_int64()
        count = self.lib.scan_indices(
            points.ctypes.data, times.ctypes.data, n, lower, upper,
            upright.ctypes.data if upright is not None else None, bounds.ctypes.data,
            len(boxes), indices.ctypes.data, ctypes.byref(removed))
        return indices[:count], removed.value

    def visible_pixels(self, local, rotation, translation, projection, width, height, roi, max_depth):
        intrinsics = _array([projection[k] for k in ('fx', 'fy', 'cx', 'cy')], np.float64)
        if not (intrinsics[0] > 0 and intrinsics[1] > 0 and width > 0 and height > 0):
            raise ValueError('intrinsics and image dimensions must be positive')
        if not 0.5 < max_depth:
            raise ValueError('camera depth limits are invalid')
        # Keep the calibrated matrix products on the same NumPy/BLAS path as the reference.
        camera = _array(local @ rotation.T + translation, np.float64)
        n = len(camera)
        if camera.shape != (n, 3):
            raise ValueError('Invalid projected coordinates')
        nearest = np.full(((width + 1)//2) * ((height + 1)//2), np.inf)
        indices = np.empty(n, dtype=np.int64)
        pixels = np.empty((n, 2), dtype=np.int32)
        count = self.lib.visible_pixels(camera.ctypes.data, n, intrinsics.ctypes.data, width,
                                        height, roi, max_depth, nearest.ctypes.data,
                                        indices.ctypes.data, pixels.ctypes.data)
        return indices[:count], pixels[:count]


_path = NATIVE / 'libperception_native.so'
kernels = PerceptionKernels(_path) if _path.is_file() else None


def normalization_table(mean, std):
    # Each possible byte takes the same float32 operations as frozen training.
    values = np.arange(256, dtype=np.float32)[:, None]
    return _array(((values / 255.0 - mean) / std).T, np.float32)


def normalize_chw(canvas, table):
    if canvas.dtype != np.uint8 or canvas.ndim != 3 or canvas.shape[2] != 3:
        raise ValueError('expected HxWx3 uint8 RGB image')
    table = _array(table, np.float32)
    if table.shape != (3, 256):
        raise ValueError('Invalid RGB normalization table')
    h, w = canvas.shape[:2]
    out = np.empty((3, h, w), dtype=np.float32)
    if kernels is None:
        for channel in range(3):
            out[channel] = table[channel, canvas[:, :, channel]]
    else:
        rgb = _array(canvas, np.uint8)
        kernels.lib.normalize_rgb_chw(rgb.ctypes.data, h*w, table.ctypes.data, out.ctypes.data)
    return out


def logits_bytes(scores):
    """One owned ROS payload per message, including when the input is a strided view."""
    packed = array('B')
    packed.frombytes(memoryview(np.ascontiguousarray(scores, dtype='<f4')).cast('B'))
    return packed
